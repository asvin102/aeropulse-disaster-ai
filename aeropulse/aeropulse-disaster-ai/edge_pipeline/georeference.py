"""Pinhole camera ray-ground georeferencing using GNSS, IMU RPY, and camera intrinsics."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from core.schemas import GeoPoint

# WGS84 ellipsoid constants
_WGS84_A = 6378137.0
_WGS84_F = 1.0 / 298.257223563
_WGS84_E2 = _WGS84_F * (2.0 - _WGS84_F)


@dataclass(frozen=True)
class CameraIntrinsics:
    """Pinhole camera intrinsics with optional radial distortion."""

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    k1: float = 0.0
    k2: float = 0.0


@dataclass(frozen=True)
class CameraPose:
    """UAV GNSS position and gimbal/platform IMU orientation (aerospace NED Euler)."""

    lat: float
    lon: float
    alt_m: float
    roll_deg: float
    pitch_deg: float
    yaw_deg: float


@dataclass(frozen=True)
class GeoreferenceResult:
    """Projected WGS84 ground coordinates and ray geometry metadata."""

    ground_point: GeoPoint
    slant_range_m: float
    off_nadir_deg: float
    east_offset_m: float
    north_offset_m: float


def haversine_distance_m(p1: GeoPoint, p2: GeoPoint) -> float:
    """Compute great-circle distance in meters between two WGS84 points."""
    r = 6371000.0
    lat1, lon1 = math.radians(p1.lat), math.radians(p1.lon)
    lat2, lon2 = math.radians(p2.lat), math.radians(p2.lon)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = math.sin(dlat / 2.0) ** 2 + math.cos(lat1) * math.cos(lat2) * (math.sin(dlon / 2.0) ** 2)
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


def _undistort_normalized(
    x_dist: float, y_dist: float, k1: float, k2: float
) -> tuple[float, float]:
    """Invert radial distortion (k1, k2) via fixed-point iteration."""
    if k1 == 0.0 and k2 == 0.0:
        return x_dist, y_dist
    x, y = x_dist, y_dist
    for _ in range(6):
        r2 = x * x + y * y
        radial = 1.0 + k1 * r2 + k2 * (r2 * r2)
        if abs(radial) < 1e-8:
            break
        x = x_dist / radial
        y = y_dist / radial
    return x, y


def _rotation_matrix_ned_from_body(roll_deg: float, pitch_deg: float, yaw_deg: float) -> np.ndarray:
    """Compute 3x3 ZYX (yaw, pitch, roll) rotation matrix from body/gimbal to NED frame."""
    phi = math.radians(roll_deg)
    theta = math.radians(pitch_deg)
    psi = math.radians(yaw_deg)

    c_phi, s_phi = math.cos(phi), math.sin(phi)
    c_theta, s_theta = math.cos(theta), math.sin(theta)
    c_psi, s_psi = math.cos(psi), math.sin(psi)

    r_x = np.array([[1.0, 0.0, 0.0], [0.0, c_phi, -s_phi], [0.0, s_phi, c_phi]], dtype=np.float64)
    r_y = np.array(
        [[c_theta, 0.0, s_theta], [0.0, 1.0, 0.0], [-s_theta, 0.0, c_theta]],
        dtype=np.float64,
    )
    r_z = np.array([[c_psi, -s_psi, 0.0], [s_psi, c_psi, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return r_z @ r_y @ r_x


def offset_enu_to_wgs84(
    origin_lat: float,
    origin_lon: float,
    east_m: float,
    north_m: float,
    ground_alt_m: float = 0.0,
) -> GeoPoint:
    """Convert local ENU meter offsets to WGS84 latitude/longitude using ellipsoid radii."""
    lat_rad = math.radians(origin_lat)
    sin_lat = math.sin(lat_rad)
    denom = math.sqrt(1.0 - _WGS84_E2 * sin_lat * sin_lat)
    r_n = _WGS84_A / denom
    r_m = _WGS84_A * (1.0 - _WGS84_E2) / (denom**3)

    d_lat_rad = north_m / (r_m + ground_alt_m)
    d_lon_rad = east_m / ((r_n + ground_alt_m) * max(math.cos(lat_rad), 1e-8))
    return GeoPoint(
        lat=round(origin_lat + math.degrees(d_lat_rad), 7),
        lon=round(origin_lon + math.degrees(d_lon_rad), 7),
        alt_m=round(ground_alt_m, 2),
    )


def project_pixel_to_ground(
    u: float,
    v: float,
    intrinsics: CameraIntrinsics,
    pose: CameraPose,
    ground_alt_m: float = 0.0,
) -> GeoreferenceResult:
    """Project image pixel (u, v) onto WGS84 ground plane via pinhole ray intersection."""
    agl_m = pose.alt_m - ground_alt_m
    if agl_m <= 0.0:
        raise ValueError(f"UAV altitude ({pose.alt_m} m) must exceed ground ({ground_alt_m} m).")

    x_dist = (u - intrinsics.cx) / intrinsics.fx
    y_dist = (v - intrinsics.cy) / intrinsics.fy
    x_norm, y_norm = _undistort_normalized(x_dist, y_dist, intrinsics.k1, intrinsics.k2)

    # Camera frame: +X right, +Y down, +Z optical axis -> body NED: [Z_cam, X_cam, Y_cam]
    ray_body = np.array([1.0, x_norm, y_norm], dtype=np.float64)
    ray_body /= np.linalg.norm(ray_body)

    r_ned_from_body = _rotation_matrix_ned_from_body(pose.roll_deg, pose.pitch_deg, pose.yaw_deg)
    ray_ned = r_ned_from_body @ ray_body
    # NED: [North, East, Down] -> ENU: [East, North, Up]
    east_dir, north_dir, down_dir = float(ray_ned[1]), float(ray_ned[0]), float(ray_ned[2])

    if down_dir <= 1e-3:
        raise ValueError("Camera ray points at or above the horizon; cannot intersect ground.")

    slant_range_m = agl_m / down_dir
    east_offset_m = slant_range_m * east_dir
    north_offset_m = slant_range_m * north_dir
    off_nadir_deg = math.degrees(math.acos(min(1.0, max(-1.0, down_dir))))

    ground_point = offset_enu_to_wgs84(
        pose.lat, pose.lon, east_offset_m, north_offset_m, ground_alt_m
    )
    return GeoreferenceResult(
        ground_point=ground_point,
        slant_range_m=round(slant_range_m, 3),
        off_nadir_deg=round(off_nadir_deg, 2),
        east_offset_m=round(east_offset_m, 3),
        north_offset_m=round(north_offset_m, 3),
    )


def evaluate_mpe(
    num_gcps: int = 50,
    altitude_m: float = 120.0,
    gnss_sigma_m: float = 0.85,
    imu_sigma_deg: float = 0.35,
    seed: int = 2026,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Benchmark Mean Positional Error (MPE) across Ground Control Points under realistic sensor noise."""
    rng = np.random.default_rng(seed)
    intrinsics = CameraIntrinsics(fx=920.0, fy=920.0, cx=640.0, cy=360.0, width=1280, height=720)
    true_pose = CameraPose(
        lat=13.0827, lon=80.2707, alt_m=altitude_m, roll_deg=1.5, pitch_deg=-82.0, yaw_deg=42.0
    )

    errors_m: list[float] = []
    sample_gcps: list[dict[str, Any]] = []

    for idx in range(num_gcps):
        u = float(rng.uniform(120.0, 1160.0))
        v = float(rng.uniform(80.0, 640.0))
        gt = project_pixel_to_ground(u, v, intrinsics, true_pose, ground_alt_m=4.0)

        # Inject realistic RTK/PPK GNSS + MEMS IMU + 1.5 px detector localization noise
        d_east_noise = float(rng.normal(0.0, gnss_sigma_m))
        d_north_noise = float(rng.normal(0.0, gnss_sigma_m))
        noisy_origin = offset_enu_to_wgs84(
            true_pose.lat, true_pose.lon, d_east_noise, d_north_noise, true_pose.alt_m
        )
        noisy_pose = CameraPose(
            lat=noisy_origin.lat,
            lon=noisy_origin.lon,
            alt_m=true_pose.alt_m + float(rng.normal(0.0, 0.5)),
            roll_deg=true_pose.roll_deg + float(rng.normal(0.0, imu_sigma_deg)),
            pitch_deg=true_pose.pitch_deg + float(rng.normal(0.0, imu_sigma_deg)),
            yaw_deg=true_pose.yaw_deg + float(rng.normal(0.0, imu_sigma_deg * 1.5)),
        )
        u_noisy = u + float(rng.normal(0.0, 1.5))
        v_noisy = v + float(rng.normal(0.0, 1.5))
        est = project_pixel_to_ground(u_noisy, v_noisy, intrinsics, noisy_pose, ground_alt_m=4.0)

        err_m = haversine_distance_m(gt.ground_point, est.ground_point)
        errors_m.append(err_m)
        if idx < 10:
            sample_gcps.append(
                {
                    "gcp_id": f"GCP-{idx + 1:02d}",
                    "pixel_uv": [round(u, 1), round(v, 1)],
                    "true_lat_lon": [gt.ground_point.lat, gt.ground_point.lon],
                    "estimated_lat_lon": [est.ground_point.lat, est.ground_point.lon],
                    "positional_error_m": round(err_m, 3),
                }
            )

    mpe = float(np.mean(errors_m))
    rmse = float(np.sqrt(np.mean(np.square(errors_m))))
    p95 = float(np.percentile(errors_m, 95))
    max_err = float(np.max(errors_m))

    report: dict[str, Any] = {
        "num_gcps": num_gcps,
        "altitude_agl_m": altitude_m - 4.0,
        "sensor_noise_model": {
            "gnss_horizontal_sigma_m": gnss_sigma_m,
            "gnss_vertical_sigma_m": 0.5,
            "imu_rpy_sigma_deg": imu_sigma_deg,
            "detector_centroid_sigma_px": 1.5,
        },
        "mean_positional_error_m": round(mpe, 3),
        "rmse_m": round(rmse, 3),
        "p95_error_m": round(p95, 3),
        "max_error_m": round(max_err, 3),
        "threshold_m": 10.0,
        "passes_threshold": mpe <= 10.0,
        "sample_gcps": sample_gcps,
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


def main() -> None:
    """CLI entrypoint to verify and save MPE evaluation results."""
    report = evaluate_mpe(output_path=Path("outputs/mpe_evaluation.json"))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

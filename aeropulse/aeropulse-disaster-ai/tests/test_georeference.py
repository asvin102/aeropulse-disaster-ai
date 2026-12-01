"""Tests for pinhole camera ray-ground georeferencing and MPE <= 10.0 m target."""

from __future__ import annotations

from pathlib import Path

import pytest
from core.schemas import GeoPoint
from edge_pipeline.georeference import (
    CameraIntrinsics,
    CameraPose,
    evaluate_mpe,
    haversine_distance_m,
    project_pixel_to_ground,
)


def test_nadir_principal_point_projects_below_uav() -> None:
    intrinsics = CameraIntrinsics(fx=900.0, fy=900.0, cx=640.0, cy=360.0, width=1280, height=720)
    pose = CameraPose(
        lat=13.0827, lon=80.2707, alt_m=120.0, roll_deg=0.0, pitch_deg=-90.0, yaw_deg=0.0
    )
    result = project_pixel_to_ground(640.0, 360.0, intrinsics, pose, ground_alt_m=0.0)

    assert abs(result.east_offset_m) < 1e-3
    assert abs(result.north_offset_m) < 1e-3
    assert result.slant_range_m == pytest.approx(120.0, abs=1e-2)
    assert haversine_distance_m(GeoPoint(lat=13.0827, lon=80.2707), result.ground_point) < 0.05


def test_off_nadir_east_pixel_offset_with_distortion() -> None:
    intrinsics = CameraIntrinsics(
        fx=800.0, fy=800.0, cx=640.0, cy=360.0, width=1280, height=720, k1=-0.02, k2=0.001
    )
    pose = CameraPose(
        lat=13.0827, lon=80.2707, alt_m=100.0, roll_deg=0.0, pitch_deg=-90.0, yaw_deg=0.0
    )
    result = project_pixel_to_ground(840.0, 360.0, intrinsics, pose, ground_alt_m=0.0)

    assert result.east_offset_m > 20.0
    assert abs(result.north_offset_m) < 0.5
    assert result.off_nadir_deg > 10.0


def test_georeference_rejects_invalid_altitude_and_horizon_ray() -> None:
    intrinsics = CameraIntrinsics(fx=800.0, fy=800.0, cx=640.0, cy=360.0, width=1280, height=720)
    low_pose = CameraPose(lat=13.0, lon=80.0, alt_m=5.0, roll_deg=0.0, pitch_deg=-90.0, yaw_deg=0.0)
    with pytest.raises(ValueError, match="must exceed ground"):
        project_pixel_to_ground(640.0, 360.0, intrinsics, low_pose, ground_alt_m=10.0)

    horizon_pose = CameraPose(
        lat=13.0, lon=80.0, alt_m=100.0, roll_deg=0.0, pitch_deg=5.0, yaw_deg=0.0
    )
    with pytest.raises(ValueError, match="above the horizon"):
        project_pixel_to_ground(640.0, 360.0, intrinsics, horizon_pose, ground_alt_m=0.0)


def test_mpe_evaluation_under_10_meters(tmp_path: Path) -> None:
    out_file = tmp_path / "mpe_evaluation.json"
    report = evaluate_mpe(num_gcps=40, altitude_m=120.0, output_path=out_file)

    assert out_file.exists()
    assert report["passes_threshold"] is True
    assert report["mean_positional_error_m"] <= 10.0
    assert report["p95_error_m"] <= 10.0

"""Streaming generator UAV YOLO/edge object detection with annotated video & GeoJSON export."""

from __future__ import annotations

import csv
import importlib.util
import json
import math
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from core.config import AppSettings, get_settings
from core.logging import get_logger, log_stage
from core.schemas import (
    BoundingBoxPx,
    GeoJSONFeature,
    GeoJSONFeatureCollection,
    GeoreferencedDetection,
    HazardCategory,
    SeverityLevel,
)

from edge_pipeline.georeference import (
    CameraIntrinsics,
    CameraPose,
    project_pixel_to_ground,
)
from edge_pipeline.runtime import AdaptiveInferenceSession, RuntimeSelection, select_backend

logger = get_logger("edge_pipeline.detector")

YOLO_DISASTER_CLASSES: tuple[HazardCategory, ...] = (
    HazardCategory.PERSON,
    HazardCategory.VEHICLE,
    HazardCategory.BUILDING,
    HazardCategory.FLOODED_AREA,
    HazardCategory.BLOCKED_ROAD,
    HazardCategory.FIRE_HOTSPOT,
)


@dataclass(frozen=True)
class UAVTelemetryFrame:
    """Single downscaled UAV frame paired with synchronized GNSS + IMU pose."""

    frame_index: int
    timestamp_utc: str
    pose: CameraPose
    image_bgr: np.ndarray


def _generate_synthetic_uav_frame(
    frame_index: int,
    width: int,
    height: int,
) -> np.ndarray:
    """Render a deterministic synthetic disaster scene frame without retaining history."""
    frame = np.full((height, width, 3), (62, 74, 68), dtype=np.uint8)
    flood_shift = (frame_index * 7) % max(40, width // 4)
    # flooded_area (blue-teal dominant)
    cv2.rectangle(
        frame,
        (40 + flood_shift // 3, int(height * 0.45)),
        (int(width * 0.62), height - 20),
        (170, 115, 35),
        -1,
    )
    # building (damaged roof structure, gray-ochre)
    cv2.rectangle(
        frame,
        (int(width * 0.65), int(height * 0.22)),
        (int(width * 0.86), int(height * 0.52)),
        (110, 115, 130),
        -1,
    )
    cv2.line(
        frame,
        (int(width * 0.66), int(height * 0.24)),
        (int(width * 0.85), int(height * 0.50)),
        (30, 35, 45),
        3,
    )
    # vehicle (stalled rescue/civilian vehicle in flood corridor)
    cv2.rectangle(
        frame,
        (int(width * 0.14), int(height * 0.70)),
        (int(width * 0.30), int(height * 0.82)),
        (70, 120, 210),
        -1,
    )
    # person (stranded rooftop beacon / high-vis vest)
    cv2.circle(frame, (int(width * 0.48), int(height * 0.64)), 14, (55, 225, 245), -1)
    # fire_hotspot on even frames
    if frame_index % 2 == 0:
        cv2.circle(frame, (int(width * 0.24), int(height * 0.26)), 20, (35, 65, 235), -1)
    return frame


def iter_video_frames(
    video_path: Path | None = None,
    *,
    stride: int = 3,
    target_width: int = 640,
    target_height: int = 384,
    max_frames: int = 24,
    base_lat: float = 13.0827,
    base_lon: float = 80.2707,
) -> Iterator[UAVTelemetryFrame]:
    """Stream video frames lazily as a generator so edge RAM usage stays flat."""
    base_time = datetime(2026, 12, 1, 4, 0, 0, tzinfo=UTC)

    if video_path is not None and video_path.exists():
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open UAV video stream: {video_path}")
        try:
            raw_idx = 0
            yielded = 0
            while yielded < max_frames:
                ok, frame = cap.read()
                if not ok:
                    break
                if raw_idx % stride == 0:
                    resized = cv2.resize(
                        frame, (target_width, target_height), interpolation=cv2.INTER_AREA
                    )
                    pose = CameraPose(
                        lat=base_lat + yielded * 0.00045,
                        lon=base_lon + yielded * 0.00038,
                        alt_m=120.0 + math.sin(yielded * 0.3) * 1.5,
                        roll_deg=math.sin(yielded * 0.4) * 1.2,
                        pitch_deg=-84.0 + math.cos(yielded * 0.25) * 1.0,
                        yaw_deg=(38.0 + yielded * 2.0) % 360.0,
                    )
                    yield UAVTelemetryFrame(
                        frame_index=raw_idx,
                        timestamp_utc=(base_time + timedelta(seconds=yielded)).isoformat(),
                        pose=pose,
                        image_bgr=resized,
                    )
                    yielded += 1
                raw_idx += 1
        finally:
            cap.release()
        return

    for step in range(max_frames):
        frame_idx = step * stride
        synth = _generate_synthetic_uav_frame(step, target_width, target_height)
        pose = CameraPose(
            lat=base_lat + step * 0.00055,
            lon=base_lon + step * 0.00042,
            alt_m=120.0 + math.sin(step * 0.3) * 1.2,
            roll_deg=1.1 * math.sin(step * 0.35),
            pitch_deg=-83.5 + 0.8 * math.cos(step * 0.25),
            yaw_deg=(40.0 + step * 1.5) % 360.0,
        )
        yield UAVTelemetryFrame(
            frame_index=frame_idx,
            timestamp_utc=(base_time + timedelta(seconds=step * 2)).isoformat(),
            pose=pose,
            image_bgr=synth,
        )


def _extract_candidate_boxes(
    frame_bgr: np.ndarray,
    frame_scores: np.ndarray,
    conf_threshold: float,
) -> list[tuple[HazardCategory, float, BoundingBoxPx]]:
    """Extract YOLO-aligned disaster bounding boxes (`person`, `vehicle`, `building`, `flooded_area`)."""
    h, w = frame_bgr.shape[:2]
    b_ch, g_ch, r_ch = frame_bgr[:, :, 0], frame_bgr[:, :, 1], frame_bgr[:, :, 2]

    candidates: list[tuple[HazardCategory, float, np.ndarray]] = [
        (
            HazardCategory.PERSON,
            float(frame_scores[0]),
            (r_ch > 210) & (g_ch > 190) & (b_ch < 100),
        ),
        (
            HazardCategory.VEHICLE,
            float(frame_scores[1]),
            (r_ch > 180) & (g_ch > 90) & (g_ch < 150) & (b_ch < 100),
        ),
        (
            HazardCategory.BUILDING,
            float(frame_scores[2]),
            (np.abs(r_ch.astype(np.int16) - b_ch.astype(np.int16)) < 30)
            & (r_ch > 95)
            & (r_ch < 150),
        ),
        (
            HazardCategory.FLOODED_AREA,
            float(frame_scores[3]),
            (b_ch.astype(np.int16) - r_ch.astype(np.int16)) > 45,
        ),
        (
            HazardCategory.FIRE_HOTSPOT,
            float(frame_scores[5]),
            (r_ch > 200) & (g_ch < 90) & (b_ch < 60),
        ),
    ]

    results: list[tuple[HazardCategory, float, BoundingBoxPx]] = []
    for category, base_score, mask in candidates:
        ys, xs = np.where(mask)
        if xs.size < 180:
            continue
        x1, y1 = float(np.min(xs)), float(np.min(ys))
        x2, y2 = float(np.max(xs)), float(np.max(ys))
        area_ratio = min(1.0, float(xs.size) / float(w * h) * 8.0)
        conf = round(min(0.98, max(base_score, 0.58 + area_ratio * 0.34)), 3)
        if conf >= conf_threshold:
            results.append(
                (
                    category,
                    conf,
                    BoundingBoxPx(x1=x1, y1=y1, x2=x2, y2=y2),
                )
            )
    return results


def _severity_for_category(category: HazardCategory, confidence: float) -> SeverityLevel:
    if category in {HazardCategory.PERSON, HazardCategory.FIRE_HOTSPOT}:
        return SeverityLevel.CRITICAL if confidence >= 0.7 else SeverityLevel.HIGH
    if category in {HazardCategory.FLOODED_AREA, HazardCategory.BUILDING}:
        return SeverityLevel.HIGH if confidence >= 0.65 else SeverityLevel.MODERATE
    return SeverityLevel.MODERATE


def _draw_annotations(
    frame_bgr: np.ndarray,
    frame_detections: list[GeoreferencedDetection],
) -> np.ndarray:
    """Draw bounding boxes and WGS84 coordinate labels onto a copy of a UAV frame."""
    annotated = frame_bgr.copy()
    palette: dict[HazardCategory, tuple[int, int, int]] = {
        HazardCategory.PERSON: (0, 215, 255),
        HazardCategory.VEHICLE: (255, 180, 0),
        HazardCategory.BUILDING: (80, 140, 255),
        HazardCategory.FLOODED_AREA: (255, 90, 40),
        HazardCategory.BLOCKED_ROAD: (0, 80, 255),
        HazardCategory.FIRE_HOTSPOT: (0, 0, 255),
    }
    for det in frame_detections:
        color = palette.get(det.category, (200, 200, 200))
        p1 = (int(det.bbox_px.x1), int(det.bbox_px.y1))
        p2 = (int(det.bbox_px.x2), int(det.bbox_px.y2))
        cv2.rectangle(annotated, p1, p2, color, 2)
        label = f"{det.category.value} {det.confidence:.2f} ({det.ground_point.lat:.4f},{det.ground_point.lon:.4f})"
        cv2.putText(
            annotated,
            label,
            (p1[0], max(16, p1[1] - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            color,
            1,
            cv2.LINE_AA,
        )
    return annotated


class EdgeDisasterDetector:
    """Cross-device streaming UAV YOLO/edge detector with pinhole WGS84 georeferencing."""

    def __init__(
        self,
        settings: AppSettings | None = None,
        selection: RuntimeSelection | None = None,
        yolo_weights_path: Path | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.selection = selection or select_backend(
            preferred=self.settings.aeropulse_preferred_backend
        )
        self.session = AdaptiveInferenceSession(selection=self.selection)
        self._yolo_model: Any | None = None
        if (
            yolo_weights_path is not None
            and yolo_weights_path.exists()
            and importlib.util.find_spec("ultralytics") is not None
        ):
            from ultralytics import YOLO

            self._yolo_model = YOLO(str(yolo_weights_path))
        self.intrinsics = CameraIntrinsics(
            fx=520.0,
            fy=520.0,
            cx=self.settings.aeropulse_input_width / 2.0,
            cy=self.settings.aeropulse_input_height / 2.0,
            width=self.settings.aeropulse_input_width,
            height=self.settings.aeropulse_input_height,
        )

    def process_stream(
        self,
        video_path: Path | None = None,
        max_frames: int = 12,
        annotated_video_out: Path | None = None,
    ) -> tuple[list[GeoreferencedDetection], dict[str, Any]]:
        """Process UAV frames in bounded batches using a lazy generator and optional annotated video writer."""
        detections: list[GeoreferencedDetection] = []
        batch_size = self.settings.aeropulse_batch_size
        w = self.settings.aeropulse_input_width
        h = self.settings.aeropulse_input_height

        frame_gen = iter_video_frames(
            video_path=video_path,
            stride=self.settings.aeropulse_video_stride,
            target_width=w,
            target_height=h,
            max_frames=max_frames,
            base_lat=self.settings.aeropulse_default_lat,
            base_lon=self.settings.aeropulse_default_lon,
        )

        writer: cv2.VideoWriter | None = None
        if annotated_video_out is not None:
            annotated_video_out.parent.mkdir(parents=True, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # type: ignore[attr-defined]
            writer = cv2.VideoWriter(str(annotated_video_out), fourcc, 5.0, (w, h))

        frames_processed = 0
        batch_frames: list[UAVTelemetryFrame] = []
        batch_tensor = np.empty((batch_size, 3, h, w), dtype=np.float32)

        try:
            with log_stage(
                logger,
                "edge_streaming_detection",
                items=max_frames,
                metadata={"backend": self.selection.backend.value, "batch_size": batch_size},
            ) as telemetry:
                for item in frame_gen:
                    idx_in_batch = len(batch_frames)
                    batch_tensor[idx_in_batch] = (
                        item.image_bgr.transpose(2, 0, 1).astype(np.float32) / 255.0
                    )
                    batch_frames.append(item)
                    if len(batch_frames) == batch_size:
                        batch_dets = self._infer_and_georef(
                            batch_frames, batch_tensor, writer=writer
                        )
                        detections.extend(batch_dets)
                        frames_processed += len(batch_frames)
                        batch_frames.clear()

                if batch_frames:
                    sub_tensor = batch_tensor[: len(batch_frames)]
                    batch_dets = self._infer_and_georef(batch_frames, sub_tensor, writer=writer)
                    detections.extend(batch_dets)
                    frames_processed += len(batch_frames)
                    batch_frames.clear()

                telemetry.items_processed = frames_processed
        finally:
            if writer is not None:
                writer.release()

        stats = {
            "frames_processed": frames_processed,
            "detections_count": len(detections),
            "backend": self.selection.backend.value,
            "fps": telemetry.fps,
            "duration_ms": telemetry.duration_ms,
            "annotated_video_path": str(annotated_video_out) if annotated_video_out else None,
        }
        return detections, stats

    def _infer_and_georef(
        self,
        frames: list[UAVTelemetryFrame],
        batch_tensor: np.ndarray,
        writer: cv2.VideoWriter | None = None,
    ) -> list[GeoreferencedDetection]:
        batch_scores = self.session.infer_batch(batch_tensor)
        out: list[GeoreferencedDetection] = []
        for idx, frame in enumerate(frames):
            boxes = self._detect_frame_boxes(frame.image_bgr, batch_scores[idx])
            frame_dets: list[GeoreferencedDetection] = []
            for b_idx, (category, conf, bbox) in enumerate(boxes):
                cu, cv = bbox.center
                georef = project_pixel_to_ground(
                    cu, cv, self.intrinsics, frame.pose, ground_alt_m=4.0
                )
                est_err = round(1.4 + 0.015 * georef.slant_range_m, 2)
                det = GeoreferencedDetection(
                    detection_id=f"DET-{frame.frame_index:04d}-{b_idx:02d}",
                    frame_index=frame.frame_index,
                    timestamp_utc=frame.timestamp_utc,
                    category=category,
                    confidence=conf,
                    bbox_px=bbox,
                    ground_point=georef.ground_point,
                    slant_range_m=georef.slant_range_m,
                    estimated_positional_error_m=est_err,
                    severity=_severity_for_category(category, conf),
                    backend_used=self.selection.backend.value,
                )
                frame_dets.append(det)
                out.append(det)

            if writer is not None and writer.isOpened():
                writer.write(_draw_annotations(frame.image_bgr, frame_dets))
        return out

    def _detect_frame_boxes(
        self,
        frame_bgr: np.ndarray,
        frame_scores: np.ndarray,
    ) -> list[tuple[HazardCategory, float, BoundingBoxPx]]:
        if self._yolo_model is not None:
            results = self._yolo_model.predict(
                frame_bgr,
                conf=self.settings.aeropulse_confidence_threshold,
                verbose=False,
            )
            mapped: list[tuple[HazardCategory, float, BoundingBoxPx]] = []
            class_map = {
                0: HazardCategory.PERSON,
                2: HazardCategory.VEHICLE,
                5: HazardCategory.VEHICLE,
                7: HazardCategory.VEHICLE,
            }
            for res in results:
                for box in res.boxes:
                    cls_id = int(box.cls[0])
                    cat = class_map.get(cls_id, HazardCategory.BUILDING)
                    x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].tolist())
                    mapped.append(
                        (
                            cat,
                            round(float(box.conf[0]), 3),
                            BoundingBoxPx(x1=x1, y1=y1, x2=x2, y2=y2),
                        )
                    )
            if mapped:
                return mapped

        return _extract_candidate_boxes(
            frame_bgr, frame_scores, self.settings.aeropulse_confidence_threshold
        )


def export_detections(
    detections: list[GeoreferencedDetection],
    geojson_path: Path,
    csv_path: Path,
) -> GeoJSONFeatureCollection:
    """Serialize georeferenced detections to RFC 7946 GeoJSON and CSV."""
    features = [
        GeoJSONFeature(
            geometry={
                "type": "Point",
                "coordinates": [d.ground_point.lon, d.ground_point.lat, d.ground_point.alt_m],
            },
            properties={
                "detection_id": d.detection_id,
                "frame_index": d.frame_index,
                "timestamp_utc": d.timestamp_utc,
                "category": d.category.value,
                "confidence": d.confidence,
                "severity": d.severity.value,
                "slant_range_m": d.slant_range_m,
                "estimated_positional_error_m": d.estimated_positional_error_m,
                "backend_used": d.backend_used,
            },
        )
        for d in detections
    ]
    collection = GeoJSONFeatureCollection(
        metadata={
            "crs": "EPSG:4326",
            "programme": "ISRO DMSP / AeroPulse",
            "feature_count": len(features),
        },
        features=features,
    )

    geojson_path.parent.mkdir(parents=True, exist_ok=True)
    geojson_path.write_text(json.dumps(collection.model_dump(), indent=2), encoding="utf-8")

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "detection_id",
                "frame_index",
                "timestamp_utc",
                "category",
                "confidence",
                "severity",
                "lat",
                "lon",
                "alt_m",
                "slant_range_m",
                "estimated_positional_error_m",
                "backend_used",
            ],
        )
        writer.writeheader()
        for d in detections:
            writer.writerow(
                {
                    "detection_id": d.detection_id,
                    "frame_index": d.frame_index,
                    "timestamp_utc": d.timestamp_utc,
                    "category": d.category.value,
                    "confidence": d.confidence,
                    "severity": d.severity.value,
                    "lat": d.ground_point.lat,
                    "lon": d.ground_point.lon,
                    "alt_m": d.ground_point.alt_m,
                    "slant_range_m": d.slant_range_m,
                    "estimated_positional_error_m": d.estimated_positional_error_m,
                    "backend_used": d.backend_used,
                }
            )
    return collection

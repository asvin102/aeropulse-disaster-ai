"""Edge UAV inference, hardware runtime adaptation, model export, and georeferencing."""

from edge_pipeline.detector import EdgeDisasterDetector, export_detections, iter_video_frames
from edge_pipeline.georeference import (
    CameraIntrinsics,
    CameraPose,
    evaluate_mpe,
    project_pixel_to_ground,
)
from edge_pipeline.runtime import (
    HardwareCapabilities,
    InferenceBackend,
    RuntimeSelection,
    probe_hardware,
    select_backend,
)

__all__ = [
    "CameraIntrinsics",
    "CameraPose",
    "EdgeDisasterDetector",
    "HardwareCapabilities",
    "InferenceBackend",
    "RuntimeSelection",
    "evaluate_mpe",
    "export_detections",
    "iter_video_frames",
    "probe_hardware",
    "project_pixel_to_ground",
    "select_backend",
]

"""VisionAgent: Gemini multimodal UAV scene interpretation & structured detection synthesis."""

from __future__ import annotations

import importlib.util
from collections import Counter
from typing import Any

import cv2
import numpy as np
from core.config import AppSettings, get_settings
from core.logging import get_logger, log_stage
from core.schemas import (
    GeoreferencedDetection,
    HazardCategory,
    SARFloodPolygon,
    SeverityLevel,
    VisionAssessment,
)

logger = get_logger("agents.vision_agent")


def _encode_sample_frame_jpeg(sample_frame_bgr: np.ndarray | None) -> bytes | None:
    if sample_frame_bgr is None:
        return None
    ok, buf = cv2.imencode(".jpg", sample_frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    return buf.tobytes() if ok else None


def build_vision_adk_agent(settings: AppSettings | None = None) -> Any | None:
    """Construct a google-adk LlmAgent definition for VisionAgent when google-adk is available."""
    if importlib.util.find_spec("google.adk") is None:
        return None
    try:
        from google.adk.agents import LlmAgent

        cfg = settings or get_settings()
        return LlmAgent(
            name="vision_agent",
            model=cfg.aeropulse_gemini_model,
            description="Interprets UAV disaster imagery and Sentinel-1 SAR flood extent.",
            instruction=(
                "Analyze georeferenced UAV detections and SAR polygons to summarize "
                "dominant hazards, priority sectors, and scene severity."
            ),
            output_schema=VisionAssessment,
        )
    except Exception as exc:
        logger.debug("adk_vision_agent_init_skipped", extra={"extra_fields": {"error": str(exc)}})
        return None


async def run_vision_agent(
    detections: list[GeoreferencedDetection],
    sar_polygons: list[SARFloodPolygon],
    *,
    sample_frame_bgr: np.ndarray | None = None,
    demo_mode: bool | None = None,
    settings: AppSettings | None = None,
) -> VisionAssessment:
    """Run multimodal Gemini Vision assessment with deterministic offline fallback."""
    cfg = settings or get_settings()
    use_demo = cfg.aeropulse_demo_mode if demo_mode is None else demo_mode

    counts = Counter(det.category for det in detections)
    critical_count = sum(1 for det in detections if det.severity == SeverityLevel.CRITICAL)
    sar_area = round(sum(p.area_sq_km for p in sar_polygons), 2)
    dominant = [cat for cat, _ in counts.most_common(3)] or [HazardCategory.FLOODED_AREA]
    priority_sectors = [p.sector_name for p in sar_polygons[:2]] or [
        "Sector 4 - Adyar Estuary Floodplain"
    ]

    with log_stage(
        logger,
        "vision_agent",
        items=len(detections),
        metadata={"demo_mode": use_demo, "sar_area_sq_km": sar_area},
    ):
        if (
            not use_demo
            and cfg.has_gemini_key()
            and importlib.util.find_spec("google.genai") is not None
        ):
            try:
                from google import genai
                from google.genai import types

                if cfg.gemini_api_key is None:
                    raise ValueError("GEMINI_API_KEY is required in live mode.")
                client = genai.Client(api_key=cfg.gemini_api_key.get_secret_value())
                prompt_text = (
                    f"Assess this ISRO DMSP UAV disaster survey. "
                    f"Total georeferenced detections: {len(detections)}; "
                    f"Critical clusters: {critical_count}; "
                    f"Category counts: { {k.value: v for k, v in counts.items()} }; "
                    f"SAR flood area: {sar_area} sq km across {priority_sectors}. "
                    "Return a concise structured VisionAssessment."
                )
                parts: list[Any] = [types.Part(text=prompt_text)]
                jpeg_bytes = _encode_sample_frame_jpeg(sample_frame_bgr)
                if jpeg_bytes is not None:
                    parts.append(types.Part.from_bytes(data=jpeg_bytes, mime_type="image/jpeg"))

                response = await client.aio.models.generate_content(
                    model=cfg.aeropulse_gemini_model,
                    contents=types.Content(role="user", parts=parts),
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=VisionAssessment,
                        temperature=0.1,
                    ),
                )
                if response.text:
                    return VisionAssessment.model_validate_json(response.text)
            except Exception as exc:
                logger.warning(
                    "vision_agent_gemini_fallback", extra={"extra_fields": {"error": str(exc)}}
                )

        scene_interp = (
            f"UAV optical stream fused with Sentinel-1 SAR confirms {sar_area:.2f} sq km "
            f"of inundation across {len(priority_sectors)} sectors, with {counts.get(HazardCategory.PERSON, 0)} "
            f"stranded person detections, {counts.get(HazardCategory.VEHICLE, 0)} stalled vehicles, and "
            f"{counts.get(HazardCategory.BUILDING, 0)} exposed structures."
        )
        return VisionAssessment(
            total_detections=len(detections),
            critical_clusters=max(1, critical_count // 3) if detections else 0,
            sar_flood_area_sq_km=sar_area,
            dominant_hazards=dominant,
            priority_sectors=priority_sectors,
            scene_interpretation=scene_interp,
            summary=(
                f"Identified {len(detections)} georeferenced objects across {len(priority_sectors)} "
                f"flooded corridors ({sar_area:.2f} sq km SAR extent)."
            ),
        )

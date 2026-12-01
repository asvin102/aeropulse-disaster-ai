"""DamageAgent: Structural/road damage scoring and ISRO DMSP priority zone ranking."""

from __future__ import annotations

import importlib.util
from typing import Any

from core.config import AppSettings, get_settings
from core.logging import get_logger, log_stage
from core.schemas import (
    DamageAssessment,
    GeoreferencedDetection,
    HazardCategory,
    LiveHazardEvent,
    PriorityZone,
    SeverityLevel,
    SpatialAnalysis,
    VisionAssessment,
)

logger = get_logger("agents.damage_agent")


def build_damage_adk_agent(settings: AppSettings | None = None) -> Any | None:
    """Construct a google-adk LlmAgent definition for DamageAgent."""
    if importlib.util.find_spec("google.adk") is None:
        return None
    try:
        from google.adk.agents import LlmAgent

        cfg = settings or get_settings()
        return LlmAgent(
            name="damage_agent",
            model=cfg.aeropulse_gemini_model,
            description="Scores structural and road damage and ranks priority rescue zones.",
            instruction="Compute ISRO DMSP severity tier, damage scores, and ranked priority zones.",
            output_schema=DamageAssessment,
        )
    except Exception:
        return None


async def run_damage_agent(
    detections: list[GeoreferencedDetection],
    vision: VisionAssessment,
    spatial: SpatialAnalysis,
    live_hazards: list[LiveHazardEvent],
    *,
    demo_mode: bool | None = None,
    settings: AppSettings | None = None,
) -> DamageAssessment:
    """Score structural/road damage and rank priority zones with Gemini structured output."""
    cfg = settings or get_settings()
    use_demo = cfg.aeropulse_demo_mode if demo_mode is None else demo_mode

    persons = sum(1 for d in detections if d.category == HazardCategory.PERSON)
    buildings = sum(1 for d in detections if d.category == HazardCategory.BUILDING)
    vehicles = sum(1 for d in detections if d.category == HazardCategory.VEHICLE)
    flooded = sum(1 for d in detections if d.category == HazardCategory.FLOODED_AREA)

    structural_score = round(
        min(100.0, 22.0 + buildings * 3.8 + vision.sar_flood_area_sq_km * 4.5), 1
    )
    road_score = round(min(100.0, 18.0 + vehicles * 4.2 + len(spatial.blocked_corridors) * 11.0), 1)
    composite = (structural_score + road_score) / 2.0

    if (
        persons > 0
        or any(h.severity == SeverityLevel.CRITICAL for h in live_hazards)
        or composite >= 65.0
    ):
        overall = SeverityLevel.CRITICAL
        tier: str = "Tier-3 National"
    elif composite >= 45.0:
        overall = SeverityLevel.HIGH
        tier = "Tier-2 State"
    else:
        overall = SeverityLevel.MODERATE
        tier = "Tier-1 Local"

    priority_zones = [
        PriorityZone(
            rank=1,
            sector_name=vision.priority_sectors[0]
            if vision.priority_sectors
            else "Sector 4 - Adyar Estuary",
            risk_score=round(min(99.0, composite + 18.0), 1),
            severity=SeverityLevel.CRITICAL,
            reason=f"{persons} stranded person detections inside SAR flood boundary.",
        ),
        PriorityZone(
            rank=2,
            sector_name=vision.priority_sectors[1]
            if len(vision.priority_sectors) > 1
            else "Sector 2 - Cooum Corridor",
            risk_score=round(min(95.0, road_score + 8.0), 1),
            severity=SeverityLevel.HIGH,
            reason=f"{vehicles} stalled vehicles and arterial road inundation blocking ambulances.",
        ),
        PriorityZone(
            rank=3,
            sector_name="Manali Industrial & Substation Belt",
            risk_score=round(min(90.0, structural_score), 1),
            severity=SeverityLevel.HIGH,
            reason="Thermal hotspot proximity to critical power and fuel infrastructure.",
        ),
    ]

    with log_stage(
        logger,
        "damage_agent",
        items=len(detections),
        metadata={"overall_severity": overall.value, "tier": tier},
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
                prompt = (
                    f"Given Vision summary: {vision.summary}; Spatial summary: {spatial.summary}; "
                    f"Counts(persons={persons}, buildings={buildings}, vehicles={vehicles}, flooded={flooded}); "
                    f"Live hazards={len(live_hazards)}, produce a structured DamageAssessment."
                )
                response = await client.aio.models.generate_content(
                    model=cfg.aeropulse_gemini_model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=DamageAssessment,
                        temperature=0.1,
                    ),
                )
                if response.text:
                    return DamageAssessment.model_validate_json(response.text)
            except Exception as exc:
                logger.warning(
                    "damage_agent_gemini_fallback", extra={"extra_fields": {"error": str(exc)}}
                )

        return DamageAssessment(
            overall_severity=overall,
            isro_dmsp_alert_tier=tier,  # type: ignore[arg-type]
            structural_damage_score=structural_score,
            road_disruption_score=road_score,
            estimated_affected_population=int(
                1800 + vision.sar_flood_area_sq_km * 1450 + persons * 65
            ),
            damaged_structures_count=max(1, buildings),
            stranded_individuals_count=max(1, persons),
            priority_zones=priority_zones,
            critical_infrastructure_at_risk=[
                "Adyar 110kV Grid Substation",
                "Kotturpuram Arterial Bridge",
                "Guindy Emergency Medical Supply Depot",
            ],
            confidence_score=0.91,
            rationale=(
                f"Structural score {structural_score}/100 and road disruption {road_score}/100 "
                f"across {vision.sar_flood_area_sq_km:.2f} sq km SAR flood zone warrant {tier} activation."
            ),
        )

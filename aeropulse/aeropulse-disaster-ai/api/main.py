"""FastAPI backend serving the accessible dashboard and AeroPulse agent endpoints."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any

import uvicorn
from agents.orchestrator import run_mission_pipeline
from agents.voice_translator import (
    SUPPORTED_LANGUAGES,
    GeminiLiveFieldInterpreter,
    GeminiLiveVoiceAssistant,
)
from core.config import AppSettings, get_settings
from core.logging import configure_logging, get_logger
from core.schemas import GeoJSONFeatureCollection, MissionReport
from core.security import (
    MAX_UPLOAD_BYTES,
    SecurityValidationError,
    safe_resolve_path,
    sanitize_filename,
    validate_payload_size,
)
from edge_pipeline.runtime import select_backend
from fastapi import FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

logger = get_logger("api.main")

DASHBOARD_PATH = Path(__file__).resolve().parent.parent / "dashboard" / "index.html"
UPLOADS_BASE_DIR = Path(__file__).resolve().parent.parent / "uploads"


class VoiceAssistantRequest(BaseModel):
    """Input payload for Responder Voice Mode."""

    transcript: str = Field(..., min_length=1, max_length=1000)


class FieldInterpretRequest(BaseModel):
    """Input payload for Field Interpreter Mode."""

    transcript: str = Field(..., min_length=1, max_length=1000)
    source_language: str = Field(default="en", min_length=2, max_length=10)
    target_language: str = Field(default="ta", min_length=2, max_length=10)


def create_app(settings: AppSettings | None = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    cfg = settings or get_settings()
    configure_logging(level=cfg.aeropulse_log_level, json_logs=cfg.aeropulse_log_json)

    application = FastAPI(
        title="AeroPulse Disaster AI",
        description="ISRO DMSP-aligned Agentic UAV + SAR Disaster Assessment API",
        version="1.0.0",
    )

    @application.middleware("http")
    async def add_security_headers(request: Request, call_next: Any) -> Response:
        response: Response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        return response

    @application.get("/", response_class=HTMLResponse)
    async def serve_dashboard() -> HTMLResponse:
        if not DASHBOARD_PATH.exists():
            raise HTTPException(status_code=404, detail="Dashboard HTML not found.")
        return HTMLResponse(content=DASHBOARD_PATH.read_text(encoding="utf-8"))

    @application.get("/api/health")
    async def health() -> dict[str, Any]:
        sel = select_backend(preferred=cfg.aeropulse_preferred_backend)
        return {
            "status": "ok",
            "demo_mode": cfg.aeropulse_demo_mode,
            "backend": sel.backend.value,
            "precision": sel.precision,
            "device_label": sel.device_label,
            "supported_languages": SUPPORTED_LANGUAGES,
        }

    @application.get("/api/mission", response_model=MissionReport)
    async def get_mission_report() -> MissionReport:
        report_path = cfg.outputs_dir / "mission_report_demo.json"
        if report_path.exists():
            data = json.loads(report_path.read_text(encoding="utf-8"))
            return MissionReport.model_validate(data)
        return await run_mission_pipeline(demo_mode=True, write_outputs=True, settings=cfg)

    @application.post("/api/mission/run", response_model=MissionReport)
    async def run_mission(
        video: Annotated[UploadFile | None, File()] = None,
    ) -> MissionReport:
        saved_video: Path | None = None
        if video is not None and video.filename:
            try:
                safe_name = sanitize_filename(
                    video.filename,
                    allowed_extensions=frozenset({".mp4", ".avi", ".mov", ".mkv"}),
                )
                UPLOADS_BASE_DIR.mkdir(parents=True, exist_ok=True)
                target_path = safe_resolve_path(UPLOADS_BASE_DIR, safe_name)
                raw_bytes = await video.read()
                validate_payload_size(raw_bytes, MAX_UPLOAD_BYTES)
                target_path.write_bytes(raw_bytes)
                saved_video = target_path
            except SecurityValidationError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

        return await run_mission_pipeline(
            video_path=saved_video,
            demo_mode=cfg.aeropulse_demo_mode,
            write_outputs=True,
            settings=cfg,
        )

    @application.get("/api/detections.geojson")
    async def get_detections_geojson() -> JSONResponse:
        geojson_path = cfg.outputs_dir / "detections.geojson"
        if not geojson_path.exists():
            await run_mission_pipeline(demo_mode=True, write_outputs=True, settings=cfg)
        validated = GeoJSONFeatureCollection.model_validate_json(
            geojson_path.read_text(encoding="utf-8")
        )
        return JSONResponse(content=validated.model_dump())

    @application.get("/api/alerts/translated")
    async def get_translated_alerts() -> dict[str, Any]:
        alerts_path = cfg.outputs_dir / "translated_alerts_demo.json"
        if not alerts_path.exists():
            await run_mission_pipeline(demo_mode=True, write_outputs=True, settings=cfg)
        data: dict[str, Any] = json.loads(alerts_path.read_text(encoding="utf-8"))
        return data

    @application.post("/api/voice/assistant")
    async def voice_assistant(payload: VoiceAssistantRequest) -> dict[str, Any]:
        assistant = GeminiLiveVoiceAssistant(settings=cfg)
        res = await assistant.ask(
            transcript_text=payload.transcript,
            demo_mode=cfg.aeropulse_demo_mode,
        )
        return res.model_dump()

    @application.post("/api/voice/interpret")
    async def field_interpret(payload: FieldInterpretRequest) -> dict[str, Any]:
        if payload.target_language not in SUPPORTED_LANGUAGES:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported language code: {payload.target_language}",
            )
        interpreter = GeminiLiveFieldInterpreter(settings=cfg)
        res = await interpreter.interpret(
            source_language_code=payload.source_language,
            target_language_code=payload.target_language,
            transcript_text=payload.transcript,
            demo_mode=cfg.aeropulse_demo_mode,
        )
        return res.model_dump()

    return application


app = create_app()


def main() -> None:
    """Launch the FastAPI dashboard server via uvicorn."""
    uvicorn.run("api.main:app", host="127.0.0.1", port=8000, reload=False)


if __name__ == "__main__":
    main()

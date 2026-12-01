"""Root ADK/Gemini Multi-Agent Orchestrator coordinating edge, SAR, feeds, and dispatch."""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
from pathlib import Path
from typing import Any

from core.config import AppSettings, get_settings
from core.logging import configure_logging, get_logger, log_stage
from core.schemas import MissionReport
from data_ingestion.gee_sar import fetch_sar_flood_polygons
from data_ingestion.live_feeds import LiveFeedAggregator
from edge_pipeline.detector import EdgeDisasterDetector, export_detections, iter_video_frames
from edge_pipeline.georeference import evaluate_mpe
from edge_pipeline.runtime import benchmark_runtime

from agents.damage_agent import build_damage_adk_agent, run_damage_agent
from agents.dispatch_agent import build_dispatch_adk_agent, run_dispatch_agent
from agents.spatial_agent import build_spatial_adk_agent, run_spatial_agent
from agents.vision_agent import build_vision_adk_agent, run_vision_agent
from agents.voice_translator import (
    GeminiLiveFieldInterpreter,
    GeminiLiveVoiceAssistant,
    create_sample_pcm_wav,
    translate_dispatch_alerts,
)

logger = get_logger("agents.orchestrator")


def build_root_adk_orchestrator(settings: AppSettings | None = None) -> Any | None:
    """Build the google-adk SequentialAgent hierarchy when google-adk is available."""
    if importlib.util.find_spec("google.adk") is None:
        return None
    try:
        from google.adk.agents import SequentialAgent

        cfg = settings or get_settings()
        sub_agents = [
            a
            for a in (
                build_vision_adk_agent(cfg),
                build_spatial_adk_agent(cfg),
                build_damage_adk_agent(cfg),
                build_dispatch_adk_agent(cfg),
            )
            if a is not None
        ]
        if not sub_agents:
            return None
        return SequentialAgent(
            name="aeropulse_root_orchestrator",
            description="Coordinates Vision, Spatial, Damage, and Dispatch agents for ISRO DMSP.",
            sub_agents=sub_agents,
        )
    except Exception as exc:
        logger.debug("adk_root_init_skipped", extra={"extra_fields": {"error": str(exc)}})
        return None


async def run_mission_pipeline(
    *,
    video_path: Path | None = None,
    demo_mode: bool = True,
    max_frames: int = 12,
    write_outputs: bool = True,
    write_annotated_video: bool = False,
    settings: AppSettings | None = None,
) -> MissionReport:
    """Execute the complete AeroPulse multi-agent assessment and dispatch pipeline."""
    cfg = settings or get_settings()
    outputs_dir = cfg.outputs_dir
    incident_id = "INC-ISRO-DMSP-2026-CH04"

    # Build ADK topology (logged for auditability; executed via structured async pipeline)
    adk_root = build_root_adk_orchestrator(cfg)
    if adk_root is not None:
        logger.info(
            "adk_orchestrator_initialized",
            extra={"extra_fields": {"agent": "aeropulse_root_orchestrator"}},
        )

    with log_stage(
        logger,
        "orchestrator_mission",
        items=max_frames,
        metadata={"demo_mode": demo_mode, "incident_id": incident_id},
    ):
        # 1. Edge streaming detection + WGS84 pinhole georeferencing
        detector = EdgeDisasterDetector(settings=cfg)
        annotated_out = (outputs_dir / "annotated_demo.mp4") if write_annotated_video else None
        detections, edge_stats = detector.process_stream(
            video_path=video_path,
            max_frames=max_frames,
            annotated_video_out=annotated_out,
        )
        sample_frame = next(
            iter_video_frames(
                video_path=video_path,
                stride=cfg.aeropulse_video_stride,
                target_width=cfg.aeropulse_input_width,
                target_height=cfg.aeropulse_input_height,
                max_frames=1,
            )
        ).image_bgr

        # 2. Concurrent live feeds + Sentinel-1 SAR change detection
        live_hazards_task = asyncio.create_task(
            LiveFeedAggregator(settings=cfg).fetch_all(demo_mode=demo_mode)
        )
        sar_polygons = fetch_sar_flood_polygons(demo_mode=demo_mode, settings=cfg)
        live_hazards = await live_hazards_task

        # 3. Multi-agent pipeline: Vision -> Spatial -> Damage -> Dispatch
        vision = await run_vision_agent(
            detections,
            sar_polygons,
            sample_frame_bgr=sample_frame,
            demo_mode=demo_mode,
            settings=cfg,
        )
        spatial = await run_spatial_agent(
            detections, sar_polygons, demo_mode=demo_mode, settings=cfg
        )
        damage = await run_damage_agent(
            detections, vision, spatial, live_hazards, demo_mode=demo_mode, settings=cfg
        )
        dispatch = await run_dispatch_agent(
            incident_id, spatial, damage, demo_mode=demo_mode, settings=cfg
        )

        # 4. Multilingual alert translation (Cloud Translation API / demo fallback)
        translated_alerts = translate_dispatch_alerts(
            dispatch,
            demo_mode=demo_mode,
            settings=cfg,
            output_path=(outputs_dir / "translated_alerts_demo.json") if write_outputs else None,
        )
        dispatch = dispatch.model_copy(update={"translated_alerts": translated_alerts})

        # 5. MPE & Hardware Benchmark verification
        mpe_report = evaluate_mpe(
            output_path=(outputs_dir / "mpe_evaluation.json") if write_outputs else None
        )
        bench_report = benchmark_runtime(
            num_frames=20,
            batch_size=cfg.aeropulse_batch_size,
            width=cfg.aeropulse_input_width,
            height=cfg.aeropulse_input_height,
            output_path=(outputs_dir / "benchmark.json") if write_outputs else None,
        )

        if write_outputs:
            export_detections(
                detections,
                outputs_dir / "detections.geojson",
                outputs_dir / "detections.csv",
            )

        report = MissionReport(
            incident_id=incident_id,
            mode="demo" if demo_mode else "live",
            backend_selected=str(edge_stats["backend"]),
            vision=vision,
            spatial=spatial,
            damage=damage,
            dispatch=dispatch,
            live_hazards=live_hazards,
            sar_polygons=sar_polygons,
            mpe_meters=float(mpe_report["mean_positional_error_m"]),
            pipeline_fps=float(bench_report["measured_fps"]),
            peak_memory_mb=float(bench_report["peak_traced_alloc_mb"]),
            annotated_video_path=str(annotated_out) if annotated_out else None,
        )

        if write_outputs:
            outputs_dir.mkdir(parents=True, exist_ok=True)
            (outputs_dir / "mission_report_demo.json").write_text(
                json.dumps(report.model_dump(), indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

        return report


async def _run_demo_cli() -> None:
    cfg = get_settings()
    configure_logging(level=cfg.aeropulse_log_level, json_logs=cfg.aeropulse_log_json)
    report = await run_mission_pipeline(demo_mode=True, write_outputs=True)

    # Exercise headless Responder Voice Mode + Field Interpreter Mode
    sample_wav = create_sample_pcm_wav(duration_s=0.1)
    voice_assistant = GeminiLiveVoiceAssistant(settings=cfg)
    voice_reply = await voice_assistant.ask(
        transcript_text="Find the nearest accessible hospital near Sector 4",
        wav_bytes=sample_wav,
        demo_mode=True,
    )
    interpreter = GeminiLiveFieldInterpreter(settings=cfg)
    interp_reply = await interpreter.interpret(
        target_language_code="ta",
        wav_bytes=sample_wav,
        demo_mode=True,
    )

    summary = {
        "incident_id": report.incident_id,
        "backend_selected": report.backend_selected,
        "detections": report.vision.total_detections,
        "mpe_meters": report.mpe_meters,
        "pipeline_fps": report.pipeline_fps,
        "peak_memory_mb": report.peak_memory_mb,
        "isro_dmsp_tier": report.damage.isro_dmsp_alert_tier,
        "dispatch_orders": len(report.dispatch.orders),
        "voice_assistant_tools": voice_reply.tool_calls_executed,
        "field_interpreter_target": interp_reply.target_language,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def main() -> None:
    """CLI entrypoint for `python -m agents.orchestrator --demo`."""
    parser = argparse.ArgumentParser(description="AeroPulse Multi-Agent Disaster Orchestrator")
    parser.add_argument(
        "--demo", action="store_true", help="Run in offline deterministic demo mode."
    )
    parser.add_argument("--video", type=Path, default=None, help="Optional UAV video path.")
    args = parser.parse_args()

    if args.demo or args.video is None:
        asyncio.run(_run_demo_cli())
    else:
        asyncio.run(
            run_mission_pipeline(video_path=args.video, demo_mode=False, write_outputs=True)
        )


if __name__ == "__main__":
    main()

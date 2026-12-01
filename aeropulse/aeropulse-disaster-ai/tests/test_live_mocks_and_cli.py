"""Tests for mocked live Google APIs, video file streaming, model export, and CLI paths."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import httpx
import numpy as np
import pytest
from agents.damage_agent import run_damage_agent
from agents.dispatch_agent import compute_google_routes_eta, run_dispatch_agent
from agents.orchestrator import _run_demo_cli
from agents.orchestrator import main as orchestrator_main
from agents.spatial_agent import query_places_nearby, run_spatial_agent
from agents.vision_agent import run_vision_agent
from agents.voice_translator import (
    GeminiLiveFieldInterpreter,
    GeminiLiveVoiceAssistant,
    extract_pcm16_from_wav,
    translate_dispatch_alerts,
)
from api.main import create_app
from core.config import AppSettings
from core.schemas import (
    BoundingBoxPx,
    DamageAssessment,
    DispatchPlan,
    DispatchUnitOrder,
    GeoPoint,
    GeoreferencedDetection,
    HazardCategory,
    LiveHazardEvent,
    PriorityZone,
    SeverityLevel,
    SpatialAnalysis,
    VisionAssessment,
)
from data_ingestion.gee_sar import fetch_sar_flood_polygons
from data_ingestion.live_feeds import LiveFeedAggregator
from edge_pipeline.detector import EdgeDisasterDetector
from edge_pipeline.export_models import (
    export_for_current_device,
    export_to_coreml,
    export_to_openvino,
    export_to_tensorrt_fp16,
    quantize_onnx_int8,
)
from edge_pipeline.runtime import (
    HardwareCapabilities,
    InferenceBackend,
    RuntimeSelection,
    select_backend,
)
from fastapi.testclient import TestClient
from pydantic import SecretStr


def _sample_detection() -> GeoreferencedDetection:
    return GeoreferencedDetection(
        detection_id="DET-0001-00",
        frame_index=0,
        category=HazardCategory.PERSON,
        confidence=0.91,
        bbox_px=BoundingBoxPx(x1=100, y1=100, x2=140, y2=160),
        ground_point=GeoPoint(lat=13.08, lon=80.265, alt_m=4.0),
        slant_range_m=118.0,
        estimated_positional_error_m=2.1,
        severity=SeverityLevel.CRITICAL,
        backend_used="onnxruntime_fp32",
    )


def test_video_file_stream_and_annotated_output(tmp_path: Path) -> None:
    video_in = tmp_path / "sample_uav.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # type: ignore[attr-defined]
    writer = cv2.VideoWriter(str(video_in), fourcc, 5.0, (320, 240))
    for _i in range(6):
        frame = np.full((240, 320, 3), (60, 70, 70), dtype=np.uint8)
        cv2.rectangle(frame, (20, 120), (200, 220), (180, 110, 30), -1)
        cv2.circle(frame, (150, 150), 16, (50, 220, 240), -1)
        writer.write(frame)
    writer.release()

    cfg = AppSettings(
        aeropulse_demo_mode=True,
        aeropulse_video_stride=1,
        aeropulse_batch_size=2,
        aeropulse_input_width=320,
        aeropulse_input_height=240,
        outputs_dir=tmp_path,
    )
    detector = EdgeDisasterDetector(settings=cfg)
    annotated_out = tmp_path / "annotated.mp4"
    detections, stats = detector.process_stream(
        video_path=video_in, max_frames=4, annotated_video_out=annotated_out
    )
    assert stats["frames_processed"] == 4
    assert len(detections) > 0
    assert annotated_out.exists()
    assert annotated_out.stat().st_size > 0


def test_export_models_graceful_skip_and_dispatch(tmp_path: Path) -> None:
    onnx_file = tmp_path / "model.onnx"
    onnx_file.write_bytes(b"dummy")

    assert not export_to_tensorrt_fp16(onnx_file, tmp_path / "m.engine").exported
    assert not export_to_coreml(onnx_file, tmp_path / "m.mlpackage").exported
    assert not export_to_openvino(onnx_file, tmp_path / "m.xml").exported
    assert not quantize_onnx_int8(onnx_file, tmp_path / "m_int8.onnx").exported

    for backend in (
        InferenceBackend.TENSORRT_FP16,
        InferenceBackend.COREML_MPS,
        InferenceBackend.OPENVINO,
        InferenceBackend.ONNXRUNTIME_INT8,
    ):
        sel = RuntimeSelection(
            backend=backend,
            execution_provider="CPUExecutionProvider",
            precision="FP16",
            artifact_extension=".onnx",
            device_label="Mock",
            reason="Test",
        )
        res = export_for_current_device(onnx_file, tmp_path, selection=sel)
        assert res.backend == backend


def test_select_backend_explicit_overrides() -> None:
    caps = HardwareCapabilities(
        os_name="Linux",
        arch="x86_64",
        cpu_brand="Intel(R) Core(TM) i7",
        is_jetson=False,
        has_nvidia_gpu=False,
        has_tensorrt=False,
        has_apple_silicon=False,
        has_coreml=False,
        has_mps=False,
        has_intel_cpu_or_igpu=True,
        has_openvino=False,
        has_onnxruntime=True,
        total_ram_gb=16.0,
        device_label="Intel Host",
    )
    assert select_backend(caps).backend == InferenceBackend.OPENVINO
    assert select_backend(caps, preferred="tensorrt").backend == InferenceBackend.TENSORRT_FP16
    assert select_backend(caps, preferred="coreml").backend == InferenceBackend.COREML_MPS
    assert select_backend(caps, preferred="openvino").backend == InferenceBackend.OPENVINO


@pytest.mark.asyncio
async def test_mocked_places_and_routes_apis() -> None:
    cfg = AppSettings(
        aeropulse_demo_mode=False,
        google_maps_api_key=SecretStr("test-maps-key"),
    )

    def maps_handler(request: httpx.Request) -> httpx.Response:
        if "searchNearby" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "places": [
                        {
                            "id": "place-1",
                            "displayName": {"text": "Mock Metro Hospital"},
                            "location": {"latitude": 13.081, "longitude": 80.279},
                        }
                    ]
                },
            )
        return httpx.Response(
            200,
            json={"routes": [{"distanceMeters": 3200, "duration": "480s"}]},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(maps_handler)) as client:
        facilities = await query_places_nearby(
            GeoPoint(lat=13.0827, lon=80.2707),
            facility_types=("hospital",),
            demo_mode=False,
            settings=cfg,
            client=client,
        )
        assert facilities[0].name == "Mock Metro Hospital"

        route_eta = await compute_google_routes_eta(
            GeoPoint(lat=13.0827, lon=80.2707),
            GeoPoint(lat=13.081, lon=80.279),
            demo_mode=False,
            settings=cfg,
            client=client,
        )
        assert route_eta == (3.2, 8.0)


@pytest.mark.asyncio
async def test_mocked_live_feeds_firms_and_fallback() -> None:
    cfg = AppSettings(
        aeropulse_demo_mode=False,
        nasa_firms_map_key=SecretStr("test-firms-key"),
    )

    def error_handler(request: httpx.Request) -> httpx.Response:
        if "firms" in str(request.url):
            return httpx.Response(
                200,
                text="latitude,longitude,frp,acq_date\n13.15,80.26,55.2,2026-12-01\n",
            )
        return httpx.Response(500, json={"error": "upstream down"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(error_handler)) as client:
        agg = LiveFeedAggregator(settings=cfg, client=client)
        events = await agg.fetch_all(demo_mode=False)
        assert any(
            e.source == "NASA_FIRMS" and e.severity == SeverityLevel.CRITICAL for e in events
        )
        assert any(e.source == "USGS" for e in events)
        assert any(e.source == "GDACS" for e in events)


def test_mocked_gee_sar(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeEEObj:
        def buffer(self, *_a: Any, **_kw: Any) -> _FakeEEObj:
            return self

        def filterBounds(self, *_a: Any, **_kw: Any) -> _FakeEEObj:
            return self

        def filter(self, *_a: Any, **_kw: Any) -> _FakeEEObj:
            return self

        def select(self, *_a: Any, **_kw: Any) -> _FakeEEObj:
            return self

        def filterDate(self, *_a: Any, **_kw: Any) -> _FakeEEObj:
            return self

        def median(self) -> _FakeEEObj:
            return self

        def clip(self, *_a: Any, **_kw: Any) -> _FakeEEObj:
            return self

        def subtract(self, *_a: Any, **_kw: Any) -> _FakeEEObj:
            return self

        def lt(self, *_a: Any, **_kw: Any) -> _FakeEEObj:
            return self

        def selfMask(self) -> _FakeEEObj:
            return self

        def reduceToVectors(self, *_a: Any, **_kw: Any) -> _FakeEEObj:
            return self

        def limit(self, *_a: Any, **_kw: Any) -> _FakeEEObj:
            return self

        def getInfo(self) -> dict[str, Any]:
            return {
                "features": [
                    {
                        "geometry": {
                            "type": "Polygon",
                            "coordinates": [
                                [[80.25, 13.07], [80.28, 13.07], [80.28, 13.09], [80.25, 13.07]]
                            ],
                        },
                        "properties": {"count": 1200},
                    }
                ]
            }

    fake_ee = SimpleNamespace(
        Initialize=lambda **_kw: None,
        Geometry=SimpleNamespace(Point=lambda _pt: _FakeEEObj()),
        ImageCollection=lambda _name: _FakeEEObj(),
        Filter=SimpleNamespace(eq=lambda *_a: None, listContains=lambda *_a: None),
    )
    monkeypatch.setitem(sys.modules, "ee", fake_ee)
    monkeypatch.setattr("importlib.util.find_spec", lambda name: object() if name == "ee" else None)
    cfg = AppSettings(aeropulse_demo_mode=False, aeropulse_ee_project="test-ee")
    polys = fetch_sar_flood_polygons(demo_mode=False, settings=cfg)
    assert polys[0].polygon_id == "SAR-S1-LIVE-01"


@pytest.mark.asyncio
async def test_mocked_gemini_live_agents_and_websockets(monkeypatch: pytest.MonkeyPatch) -> None:
    sample_vision = VisionAssessment(
        total_detections=1,
        critical_clusters=1,
        sar_flood_area_sq_km=4.82,
        dominant_hazards=[HazardCategory.PERSON],
        priority_sectors=["Sector 4"],
        scene_interpretation="Mocked Gemini vision",
        summary="Mocked vision summary",
    )
    sample_damage = DamageAssessment(
        overall_severity=SeverityLevel.CRITICAL,
        isro_dmsp_alert_tier="Tier-3 National",
        structural_damage_score=72.0,
        road_disruption_score=68.0,
        estimated_affected_population=5000,
        damaged_structures_count=3,
        stranded_individuals_count=2,
        priority_zones=[
            PriorityZone(
                rank=1,
                sector_name="Sector 4",
                risk_score=91.0,
                severity=SeverityLevel.CRITICAL,
                reason="Mocked",
            )
        ],
        critical_infrastructure_at_risk=["Grid"],
        confidence_score=0.95,
        rationale="Mocked rationale",
    )

    class _FakeLiveSession:
        def __init__(self, with_tool: bool) -> None:
            self.with_tool = with_tool
            self.sent_tools: list[Any] = []

        async def __aenter__(self) -> _FakeLiveSession:
            return self

        async def __aexit__(self, *_a: Any) -> None:
            return None

        async def send_realtime_input(self, **_kw: Any) -> None:
            return None

        async def send_tool_response(self, function_responses: Any) -> None:
            self.sent_tools.extend(function_responses)

        async def receive(self) -> Any:
            if self.with_tool:
                yield SimpleNamespace(
                    tool_call=SimpleNamespace(
                        function_calls=[
                            SimpleNamespace(
                                id="call-1",
                                name="find_nearest_accessible_hospital",
                                args={"sector": "Sector 4"},
                            )
                        ]
                    ),
                    server_content=None,
                )
            yield SimpleNamespace(
                tool_call=None,
                server_content=SimpleNamespace(
                    model_turn=SimpleNamespace(
                        parts=[SimpleNamespace(inline_data=SimpleNamespace(data=b"\x01\x02"))]
                    ),
                    input_transcription=SimpleNamespace(text="hello"),
                    output_transcription=SimpleNamespace(text="Proceed to Rajiv Gandhi Hospital."),
                    turn_complete=True,
                ),
            )

    class _FakeGenAIClient:
        def __init__(self, **_kw: Any) -> None:
            async def _gen_content(**kwargs: Any) -> Any:
                schema = kwargs["config"].response_schema
                text = (
                    sample_vision.model_dump_json()
                    if schema is VisionAssessment
                    else sample_damage.model_dump_json()
                )
                return SimpleNamespace(text=text)

            self.aio = SimpleNamespace(
                models=SimpleNamespace(generate_content=_gen_content),
                live=SimpleNamespace(
                    connect=lambda **kw: _FakeLiveSession(
                        with_tool=("translate" not in str(kw.get("model", "")))
                    )
                ),
            )

    import google.genai as real_genai

    monkeypatch.setattr(real_genai, "Client", _FakeGenAIClient)

    cfg = AppSettings(aeropulse_demo_mode=False, gemini_api_key=SecretStr("fake-gemini-key"))
    det = _sample_detection()
    sar = fetch_sar_flood_polygons(demo_mode=True)
    frame = np.zeros((120, 160, 3), dtype=np.uint8)

    vis = await run_vision_agent([det], sar, sample_frame_bgr=frame, demo_mode=False, settings=cfg)
    assert vis.summary == "Mocked vision summary"

    spatial = await run_spatial_agent([det], sar, demo_mode=True, settings=cfg)
    assert isinstance(spatial, SpatialAnalysis)

    dmg = await run_damage_agent(
        [det],
        vis,
        spatial,
        [
            LiveHazardEvent(
                source="USGS",
                event_id="1",
                title="Quake",
                category="eq",
                severity=SeverityLevel.MODERATE,
                location=GeoPoint(lat=13.0, lon=80.0),
                timestamp_utc="2026-12-01",
            )
        ],
        demo_mode=False,
        settings=cfg,
    )
    assert dmg.rationale == "Mocked rationale"

    plan = await run_dispatch_agent("INC-1", spatial, dmg, demo_mode=True, settings=cfg)
    assert isinstance(plan, DispatchPlan)

    va = GeminiLiveVoiceAssistant(settings=cfg)
    va_res = await va.ask(transcript_text="Find hospital", demo_mode=False)
    assert va_res.used_live_websocket is True
    assert "find_nearest_accessible_hospital" in va_res.tool_calls_executed

    interp = GeminiLiveFieldInterpreter(settings=cfg)
    interp_res = await interp.interpret(target_language_code="ta", demo_mode=False)
    assert interp_res.used_live_websocket is True
    assert interp_res.tool_calling_enabled is False


def test_wav_validation_and_orchestrator_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import io
    import wave

    bad_wav = io.BytesIO()
    with wave.open(bad_wav, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00\x00\x00")
    with pytest.raises(ValueError, match="mono 16-bit"):
        extract_pcm16_from_wav(bad_wav.getvalue())

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["orchestrator.py", "--demo"])
    orchestrator_main()
    assert (tmp_path / "outputs" / "mission_report_demo.json").exists()


def test_api_upload_and_unsupported_language(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("api.main.UPLOADS_BASE_DIR", tmp_path / "uploads")
    cfg = AppSettings(aeropulse_demo_mode=True, outputs_dir=tmp_path)
    client = TestClient(create_app(settings=cfg))

    bad_lang = client.post(
        "/api/voice/interpret",
        json={"transcript": "Hello", "target_language": "zz"},
    )
    assert bad_lang.status_code == 400

    # Valid video upload (small MP4 payload)
    video_in = tmp_path / "upload_test.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # type: ignore[attr-defined]
    writer = cv2.VideoWriter(str(video_in), fourcc, 5.0, (160, 120))
    writer.write(np.zeros((120, 160, 3), dtype=np.uint8))
    writer.release()

    up_res = client.post(
        "/api/mission/run",
        files={"video": ("uav_clip.mp4", video_in.read_bytes(), "video/mp4")},
    )
    assert up_res.status_code == 200
    assert (
        json.loads((tmp_path / "detections.geojson").read_text(encoding="utf-8"))["type"]
        == "FeatureCollection"
    )

    # Exercise Cloud Translation offline fallback directly
    plan = DispatchPlan(
        incident_id="INC-2",
        orders=[
            DispatchUnitOrder(
                unit_id="U-1",
                agency="NDRF",
                target_sector="S4",
                target_coords=GeoPoint(lat=13.0, lon=80.0),
                assigned_route_id="R1",
                priority=1,
                objective="Rescue",
            )
        ],
        evacuation_advisory_en="Evacuate Sector 4.",
    )
    alerts = translate_dispatch_alerts(plan, target_languages=("en", "fr"), demo_mode=True)
    assert "fr" in alerts


@pytest.mark.asyncio
async def test_run_demo_cli_direct(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    await _run_demo_cli()
    assert (tmp_path / "outputs" / "mpe_evaluation.json").exists()

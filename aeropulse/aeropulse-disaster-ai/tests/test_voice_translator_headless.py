"""Headless tests for Voice Assistant, Live Translate Field Interpreter, and Cloud Translation."""

from __future__ import annotations

from pathlib import Path

import pytest
from agents.voice_translator import (
    GeminiLiveFieldInterpreter,
    GeminiLiveVoiceAssistant,
    create_sample_pcm_wav,
    extract_pcm16_from_wav,
    translate_dispatch_alerts,
)
from core.schemas import DispatchPlan, DispatchUnitOrder, GeoPoint


@pytest.mark.asyncio
async def test_responder_voice_assistant_headless_wav_and_tools() -> None:
    wav_bytes = create_sample_pcm_wav(duration_s=0.1)
    pcm, rate = extract_pcm16_from_wav(wav_bytes)
    assert rate == 16000
    assert len(pcm) > 0

    assistant = GeminiLiveVoiceAssistant()
    hospital_resp = await assistant.ask(
        transcript_text="Find the nearest accessible hospital near Sector 4",
        wav_bytes=wav_bytes,
        demo_mode=True,
    )
    assert "find_nearest_accessible_hospital" in hospital_resp.tool_calls_executed
    assert "Hospital" in hospital_resp.response_text
    assert hospital_resp.audio_pcm_bytes_len == len(pcm)

    dispatch_resp = await assistant.ask(
        transcript_text="Show active NDRF dispatch units",
        demo_mode=True,
    )
    assert "get_dispatch_plan" in dispatch_resp.tool_calls_executed

    hazard_resp = await assistant.ask(
        transcript_text="Summarize earthquakes and active fires",
        demo_mode=True,
    )
    assert "get_active_hazard_summary" in hazard_resp.tool_calls_executed


@pytest.mark.asyncio
async def test_field_interpreter_separate_session_no_tool_calling() -> None:
    wav_bytes = create_sample_pcm_wav(duration_s=0.1)
    interpreter = GeminiLiveFieldInterpreter()
    resp = await interpreter.interpret(
        target_language_code="ta",
        source_language_code="en",
        transcript_text="Please evacuate to Anna Centenary Relief Shelter immediately.",
        wav_bytes=wav_bytes,
        demo_mode=True,
    )
    assert resp.tool_calling_enabled is False
    assert resp.target_language == "ta"
    assert len(resp.translated_transcript) > 0


def test_cloud_translation_demo_outputs_file(tmp_path: Path) -> None:
    plan = DispatchPlan(
        incident_id="INC-TEST-01",
        orders=[
            DispatchUnitOrder(
                unit_id="NDRF-01",
                agency="NDRF",
                target_sector="Sector 4",
                target_coords=GeoPoint(lat=13.08, lon=80.27),
                assigned_route_id="RTE-01",
                priority=1,
                objective="Deploy boats",
            )
        ],
        evacuation_advisory_en="Urgent flood evacuation for Sector 4.",
    )
    out_file = tmp_path / "translated_alerts_demo.json"
    translated = translate_dispatch_alerts(plan, demo_mode=True, output_path=out_file)
    assert out_file.exists()
    assert {"en", "ta", "hi", "te", "bn"}.issubset(translated.keys())

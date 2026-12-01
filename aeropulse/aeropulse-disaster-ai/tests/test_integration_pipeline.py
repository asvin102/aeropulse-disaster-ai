"""End-to-end integration tests for live feeds, multi-agent pipeline, and FastAPI dashboard."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from agents.orchestrator import run_mission_pipeline
from api.main import create_app
from core.config import AppSettings
from data_ingestion.live_feeds import LiveFeedAggregator
from fastapi.testclient import TestClient


@pytest.mark.asyncio
async def test_live_feed_aggregator_with_mock_transport_and_ttl_cache() -> None:
    calls = {"usgs": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "usgs" in url or "4.5_day" in url:
            calls["usgs"] += 1
            payload = {
                "type": "FeatureCollection",
                "features": [
                    {
                        "id": "us-mock-1",
                        "properties": {
                            "mag": 5.8,
                            "place": "Bay of Bengal",
                            "time": 1700000000,
                            "title": "M 5.8 - Bay of Bengal",
                        },
                        "geometry": {"type": "Point", "coordinates": [80.5, 13.1, 10.0]},
                    }
                ],
            }
            return httpx.Response(200, json=payload)
        if "gdacs" in url:
            payload = {
                "features": [
                    {
                        "properties": {
                            "eventid": 99,
                            "eventtype": "FL",
                            "name": "Chennai Flood Mock",
                            "alertlevel": "Red",
                            "fromdate": "2026-12-01",
                        },
                        "geometry": {"type": "Point", "coordinates": [80.27, 13.08]},
                    }
                ]
            }
            return httpx.Response(200, json=payload)
        return httpx.Response(
            200, text="latitude,longitude,frp,acq_date\n13.1,80.2,30.0,2026-12-01\n"
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as mock_client:
        agg = LiveFeedAggregator(client=mock_client)
        first = await agg.fetch_all(demo_mode=False)
        second = await agg.fetch_all(demo_mode=False)
        assert len(first) >= 2
        assert len(second) >= 2
        assert calls["usgs"] == 1  # Second call served from TTL cache


@pytest.mark.asyncio
async def test_full_orchestrator_demo_pipeline(tmp_path: Path) -> None:
    cfg = AppSettings(aeropulse_demo_mode=True, outputs_dir=tmp_path)
    report = await run_mission_pipeline(
        demo_mode=True, max_frames=4, write_outputs=True, settings=cfg
    )
    assert report.mpe_meters <= 10.0
    assert report.vision.total_detections > 0
    assert len(report.dispatch.orders) >= 3
    assert (tmp_path / "detections.geojson").exists()
    assert (tmp_path / "detections.csv").exists()
    assert (tmp_path / "mpe_evaluation.json").exists()
    assert (tmp_path / "benchmark.json").exists()
    assert (tmp_path / "translated_alerts_demo.json").exists()
    assert (tmp_path / "mission_report_demo.json").exists()

    # Validate written GeoJSON is valid JSON
    geo = json.loads((tmp_path / "detections.geojson").read_text(encoding="utf-8"))
    assert geo["type"] == "FeatureCollection"


def test_fastapi_dashboard_and_endpoints(tmp_path: Path) -> None:
    cfg = AppSettings(aeropulse_demo_mode=True, outputs_dir=tmp_path)
    client = TestClient(create_app(settings=cfg))

    home = client.get("/")
    assert home.status_code == 200
    assert "Skip to main content" in home.text
    assert 'aria-live="polite"' in home.text

    mission = client.get("/api/mission")
    assert mission.status_code == 200
    assert mission.json()["mpe_meters"] <= 10.0

    geojson_res = client.get("/api/detections.geojson")
    assert geojson_res.status_code == 200
    assert geojson_res.json()["type"] == "FeatureCollection"

    alerts_res = client.get("/api/alerts/translated")
    assert alerts_res.status_code == 200
    assert "ta" in alerts_res.json()["translations"]

    voice_res = client.post(
        "/api/voice/assistant",
        json={"transcript": "Find the nearest accessible hospital near Sector 4"},
    )
    assert voice_res.status_code == 200
    assert "find_nearest_accessible_hospital" in voice_res.json()["tool_calls_executed"]

    interp_res = client.post(
        "/api/voice/interpret",
        json={"transcript": "Evacuate now", "target_language": "hi"},
    )
    assert interp_res.status_code == 200
    assert interp_res.json()["tool_calling_enabled"] is False

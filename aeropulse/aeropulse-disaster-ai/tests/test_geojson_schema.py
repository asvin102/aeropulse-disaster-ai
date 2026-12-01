"""Tests for RFC 7946 GeoJSON schema validation across UAV detections and SAR polygons."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from core.schemas import GeoJSONFeature, GeoJSONFeatureCollection
from data_ingestion.gee_sar import fetch_sar_flood_polygons, sar_polygons_to_geojson
from edge_pipeline.detector import EdgeDisasterDetector, export_detections
from pydantic import ValidationError


def test_detections_geojson_and_csv_schema(tmp_path: Path) -> None:
    detector = EdgeDisasterDetector()
    detections, stats = detector.process_stream(max_frames=3)
    assert stats["frames_processed"] == 3
    assert len(detections) > 0

    geojson_path = tmp_path / "detections.geojson"
    csv_path = tmp_path / "detections.csv"
    collection = export_detections(detections, geojson_path, csv_path)

    assert geojson_path.exists()
    assert csv_path.exists()
    parsed = GeoJSONFeatureCollection.model_validate_json(geojson_path.read_text(encoding="utf-8"))
    assert parsed.type == "FeatureCollection"
    assert len(parsed.features) == len(collection.features)
    for feat in parsed.features:
        assert feat.geometry["type"] == "Point"
        lon, lat, _ = feat.geometry["coordinates"]
        assert -180.0 <= lon <= 180.0
        assert -90.0 <= lat <= 90.0
        assert feat.properties["estimated_positional_error_m"] <= 10.0


def test_sar_polygons_geojson_schema() -> None:
    polygons = fetch_sar_flood_polygons(demo_mode=True)
    collection = sar_polygons_to_geojson(polygons)
    serialized = json.dumps(collection.model_dump())
    validated = GeoJSONFeatureCollection.model_validate_json(serialized)
    assert len(validated.features) == len(polygons)
    assert validated.features[0].geometry["type"] == "Polygon"


def test_geojson_rejects_invalid_geometry() -> None:
    with pytest.raises(ValidationError):
        GeoJSONFeature(geometry={"type": "InvalidShape", "coordinates": [0, 0]}, properties={})

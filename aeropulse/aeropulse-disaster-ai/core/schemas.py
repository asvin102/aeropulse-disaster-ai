"""Shared Pydantic v2 schemas across edge, ingestion, agents, and outputs."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class HazardCategory(StrEnum):
    """Canonical UAV & disaster detection classes (YOLO + SAR aligned)."""

    PERSON = "person"
    VEHICLE = "vehicle"
    BUILDING = "building"
    FLOODED_AREA = "flooded_area"
    BLOCKED_ROAD = "blocked_road"
    FIRE_HOTSPOT = "fire_hotspot"


class SeverityLevel(StrEnum):
    """ISRO DMSP aligned severity classification."""

    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"
    CRITICAL = "critical"


class GeoPoint(BaseModel):
    """WGS84 geographic coordinate."""

    lat: float = Field(..., ge=-90.0, le=90.0)
    lon: float = Field(..., ge=-180.0, le=180.0)
    alt_m: float = Field(default=0.0)


class BoundingBoxPx(BaseModel):
    """2D bounding box in image pixel coordinates."""

    x1: float = Field(..., ge=0.0)
    y1: float = Field(..., ge=0.0)
    x2: float = Field(..., ge=0.0)
    y2: float = Field(..., ge=0.0)

    @property
    def center(self) -> tuple[float, float]:
        """Return (cx, cy) pixel center."""
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)


class GeoreferencedDetection(BaseModel):
    """Single UAV object detection projected onto WGS84 ground coordinates."""

    detection_id: str
    frame_index: int = Field(..., ge=0)
    timestamp_utc: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    category: HazardCategory
    confidence: float = Field(..., ge=0.0, le=1.0)
    bbox_px: BoundingBoxPx
    ground_point: GeoPoint
    slant_range_m: float = Field(..., gt=0.0)
    estimated_positional_error_m: float = Field(..., ge=0.0)
    severity: SeverityLevel
    backend_used: str


class GeoJSONFeature(BaseModel):
    """RFC 7946 GeoJSON Feature with validated geometry."""

    type: Literal["Feature"] = "Feature"
    geometry: dict[str, Any]
    properties: dict[str, Any]

    @field_validator("geometry")
    @classmethod
    def _validate_geometry(cls, value: dict[str, Any]) -> dict[str, Any]:
        geom_type = value.get("type")
        if geom_type not in {
            "Point",
            "MultiPoint",
            "LineString",
            "MultiLineString",
            "Polygon",
            "MultiPolygon",
        }:
            raise ValueError(f"Unsupported GeoJSON geometry type: {geom_type!r}")
        if "coordinates" not in value:
            raise ValueError("GeoJSON geometry must include 'coordinates'.")
        return value


class GeoJSONFeatureCollection(BaseModel):
    """RFC 7946 GeoJSON FeatureCollection."""

    type: Literal["FeatureCollection"] = "FeatureCollection"
    metadata: dict[str, Any] = Field(default_factory=dict)
    features: list[GeoJSONFeature] = Field(default_factory=list)


class LiveHazardEvent(BaseModel):
    """Normalized hazard event from USGS, GDACS, or NASA FIRMS."""

    source: Literal["USGS", "GDACS", "NASA_FIRMS"]
    event_id: str
    title: str
    category: str
    severity: SeverityLevel
    location: GeoPoint
    magnitude_or_frp: float | None = None
    timestamp_utc: str
    url: str | None = None


class SARFloodPolygon(BaseModel):
    """Sentinel-1 SAR change-detection polygon."""

    polygon_id: str
    sector_name: str
    area_sq_km: float = Field(..., ge=0.0)
    mean_backscatter_drop_db: float
    confidence: float = Field(..., ge=0.0, le=1.0)
    coordinates: list[list[tuple[float, float]]]


class VisionAssessment(BaseModel):
    """Structured output produced by VisionAgent."""

    total_detections: int = Field(..., ge=0)
    critical_clusters: int = Field(..., ge=0)
    sar_flood_area_sq_km: float = Field(..., ge=0.0)
    dominant_hazards: list[HazardCategory]
    priority_sectors: list[str]
    scene_interpretation: str
    summary: str


class SafeFacility(BaseModel):
    """Emergency facility discovered via Google Places API (New) or offline snapshot."""

    place_id: str
    name: str
    facility_type: Literal["hospital", "shelter", "fire_station"]
    location: GeoPoint
    distance_km: float = Field(..., ge=0.0)
    accessible: bool = True
    phone: str | None = None


class SafeRoute(BaseModel):
    """Hazard-avoiding route computed via Google Maps Routes API."""

    route_id: str
    origin: GeoPoint
    destination: GeoPoint
    destination_name: str
    distance_km: float = Field(..., ge=0.0)
    eta_minutes: float = Field(..., ge=0.0)
    avoids_flood_zones: bool = True
    polyline_points: list[tuple[float, float]]
    advisory: str


class SpatialAnalysis(BaseModel):
    """Structured output produced by SpatialAgent."""

    nearest_facilities: list[SafeFacility]
    recommended_routes: list[SafeRoute]
    blocked_corridors: list[str]
    sar_overlap_count: int = Field(default=0, ge=0)
    summary: str


class PriorityZone(BaseModel):
    """Ranked high-risk sector produced by DamageAgent."""

    rank: int = Field(..., ge=1)
    sector_name: str
    risk_score: float = Field(..., ge=0.0, le=100.0)
    severity: SeverityLevel
    reason: str


class DamageAssessment(BaseModel):
    """Structured output produced by DamageAgent."""

    overall_severity: SeverityLevel
    isro_dmsp_alert_tier: Literal["Tier-1 Local", "Tier-2 State", "Tier-3 National"]
    structural_damage_score: float = Field(..., ge=0.0, le=100.0)
    road_disruption_score: float = Field(..., ge=0.0, le=100.0)
    estimated_affected_population: int = Field(..., ge=0)
    damaged_structures_count: int = Field(..., ge=0)
    stranded_individuals_count: int = Field(..., ge=0)
    priority_zones: list[PriorityZone]
    critical_infrastructure_at_risk: list[str]
    confidence_score: float = Field(..., ge=0.0, le=1.0)
    rationale: str


class DispatchUnitOrder(BaseModel):
    """Single unit dispatch instruction."""

    unit_id: str
    agency: Literal["NDRF", "SDRF", "Fire & Rescue", "Medical Ambulance", "ISRO DMSP Liaison"]
    target_sector: str
    target_coords: GeoPoint
    assigned_route_id: str
    priority: int = Field(..., ge=1, le=5)
    objective: str


class DispatchPlan(BaseModel):
    """Structured output produced by DispatchAgent."""

    incident_id: str
    generated_at_utc: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    orders: list[DispatchUnitOrder]
    evacuation_advisory_en: str
    translated_alerts: dict[str, str] = Field(default_factory=dict)


class MissionReport(BaseModel):
    """End-to-end aggregated report emitted by the Root Orchestrator."""

    incident_id: str
    mode: Literal["demo", "live"]
    backend_selected: str
    vision: VisionAssessment
    spatial: SpatialAnalysis
    damage: DamageAssessment
    dispatch: DispatchPlan
    live_hazards: list[LiveHazardEvent]
    sar_polygons: list[SARFloodPolygon]
    mpe_meters: float
    pipeline_fps: float
    peak_memory_mb: float
    annotated_video_path: str | None = None

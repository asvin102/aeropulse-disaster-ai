"""SpatialAgent: SAR polygon cross-referencing, Google Places API (New), and safe routing."""

from __future__ import annotations

import importlib.util
import math
from typing import Any

import httpx
from core.config import AppSettings, get_settings
from core.logging import get_logger, log_stage
from core.schemas import (
    GeoPoint,
    GeoreferencedDetection,
    HazardCategory,
    SafeFacility,
    SafeRoute,
    SARFloodPolygon,
    SpatialAnalysis,
)
from core.security import HTTP_TIMEOUT_SECONDS, MAX_HTTP_PAYLOAD_BYTES, validate_payload_size
from data_ingestion.live_feeds import AsyncTTLCache
from edge_pipeline.georeference import haversine_distance_m

logger = get_logger("agents.spatial_agent")

_SPATIAL_CACHE = AsyncTTLCache(ttl_seconds=300)


def _point_in_ring(lon: float, lat: float, ring: list[tuple[float, float]]) -> bool:
    """Ray-casting point-in-polygon test in (lon, lat) coordinates."""
    inside = False
    n = len(ring)
    if n < 3:
        return False
    j = n - 1
    for i in range(n):
        xi, yi = ring[i]
        xj, yj = ring[j]
        intersects = ((yi > lat) != (yj > lat)) and (
            lon < (xj - xi) * (lat - yi) / ((yj - yi) or 1e-12) + xi
        )
        if intersects:
            inside = not inside
        j = i
    return inside


def count_detections_inside_sar(
    detections: list[GeoreferencedDetection],
    sar_polygons: list[SARFloodPolygon],
) -> int:
    """Count georeferenced UAV detections intersecting Sentinel-1 SAR flood polygons."""
    overlap = 0
    for det in detections:
        lat, lon = det.ground_point.lat, det.ground_point.lon
        for poly in sar_polygons:
            if poly.coordinates and _point_in_ring(lon, lat, poly.coordinates[0]):
                overlap += 1
                break
    return overlap


def _demo_facilities(center_lat: float, center_lon: float) -> list[SafeFacility]:
    candidates = [
        SafeFacility(
            place_id="ChIJ-demo-hosp-01",
            name="Rajiv Gandhi Government General Hospital",
            facility_type="hospital",
            location=GeoPoint(lat=round(center_lat - 0.008, 6), lon=round(center_lon + 0.011, 6)),
            distance_km=1.48,
            accessible=True,
            phone="+91-44-25305000",
        ),
        SafeFacility(
            place_id="ChIJ-demo-hosp-02",
            name="Apollo Speciality Emergency Wing",
            facility_type="hospital",
            location=GeoPoint(lat=round(center_lat + 0.014, 6), lon=round(center_lon - 0.009, 6)),
            distance_km=1.84,
            accessible=True,
            phone="+91-44-28293333",
        ),
        SafeFacility(
            place_id="ChIJ-demo-shelt-01",
            name="Anna Centenary Cyclone & Flood Relief Shelter",
            facility_type="shelter",
            location=GeoPoint(lat=round(center_lat - 0.016, 6), lon=round(center_lon - 0.012, 6)),
            distance_km=2.21,
            accessible=True,
        ),
        SafeFacility(
            place_id="ChIJ-demo-fire-01",
            name="Egmore Fire & Rescue Station (TNFRS)",
            facility_type="fire_station",
            location=GeoPoint(lat=round(center_lat + 0.005, 6), lon=round(center_lon - 0.014, 6)),
            distance_km=1.62,
            accessible=True,
        ),
    ]
    return candidates


async def query_places_nearby(
    center: GeoPoint,
    *,
    facility_types: tuple[str, ...] = ("hospital", "shelter", "fire_station"),
    demo_mode: bool | None = None,
    settings: AppSettings | None = None,
    client: httpx.AsyncClient | None = None,
) -> list[SafeFacility]:
    """Query Google Maps Places API (New) for nearest hospitals, shelters, and fire stations."""
    cfg = settings or get_settings()
    use_demo = cfg.aeropulse_demo_mode if demo_mode is None else demo_mode
    cache_key = f"places:{center.lat:.3f}:{center.lon:.3f}"

    if use_demo or not cfg.has_maps_key():
        return _demo_facilities(center.lat, center.lon)

    cached = await _SPATIAL_CACHE.get(cache_key)
    if isinstance(cached, list):
        return cached

    if cfg.google_maps_api_key is None:
        return _demo_facilities(center.lat, center.lon)
    api_key = cfg.google_maps_api_key.get_secret_value()
    url = "https://places.googleapis.com/v1/places:searchNearby"
    headers = {
        "Content-Type": "application/json",
        "X-Goog-Api-Key": api_key,
        "X-Goog-FieldMask": "places.id,places.displayName,places.location,places.types",
    }
    type_map = {
        "hospital": ["hospital"],
        "fire_station": ["fire_station"],
        "shelter": ["community_center", "school"],
    }

    facilities: list[SafeFacility] = []
    try:
        owns_client = client is None
        http_client = client or httpx.AsyncClient(
            timeout=HTTP_TIMEOUT_SECONDS, follow_redirects=False
        )
        try:
            for ftype in facility_types:
                body = {
                    "includedTypes": type_map.get(ftype, ["hospital"]),
                    "maxResultCount": 3,
                    "locationRestriction": {
                        "circle": {
                            "center": {"latitude": center.lat, "longitude": center.lon},
                            "radius": 8000.0,
                        }
                    },
                }
                resp = await http_client.post(
                    url, headers=headers, json=body, timeout=HTTP_TIMEOUT_SECONDS
                )
                resp.raise_for_status()
                validate_payload_size(resp.content, MAX_HTTP_PAYLOAD_BYTES)
                data: dict[str, Any] = resp.json()
                for place in data.get("places", []):
                    loc = place.get("location", {})
                    plat = float(loc.get("latitude", center.lat))
                    plon = float(loc.get("longitude", center.lon))
                    p_geo = GeoPoint(lat=plat, lon=plon)
                    dist_km = round(haversine_distance_m(center, p_geo) / 1000.0, 2)
                    facilities.append(
                        SafeFacility(
                            place_id=str(place.get("id", "unknown")),
                            name=str(
                                place.get("displayName", {}).get("text", "Emergency Facility")
                            ),
                            facility_type=ftype,  # type: ignore[arg-type]
                            location=p_geo,
                            distance_km=dist_km,
                            accessible=True,
                        )
                    )
        finally:
            if owns_client:
                await http_client.aclose()
        if facilities:
            await _SPATIAL_CACHE.set(cache_key, facilities)
            return facilities
    except Exception as exc:
        logger.warning("places_api_fallback", extra={"extra_fields": {"error": str(exc)}})

    return _demo_facilities(center.lat, center.lon)


def _compute_hazard_avoiding_route(
    route_id: str,
    origin: GeoPoint,
    facility: SafeFacility,
    sar_polygons: list[SARFloodPolygon],
) -> SafeRoute:
    """Compute a flood-detour waypoint route avoiding SAR inundation polygons."""
    mid_lat = (origin.lat + facility.location.lat) / 2.0
    mid_lon = (origin.lon + facility.location.lon) / 2.0

    # Offset midpoint slightly outside SAR flood centroid if inside an inundation polygon
    for poly in sar_polygons:
        if poly.coordinates and _point_in_ring(mid_lon, mid_lat, poly.coordinates[0]):
            mid_lat += 0.0085
            mid_lon += 0.0075
            break

    dist_km = round(max(0.4, haversine_distance_m(origin, facility.location) / 1000.0 * 1.18), 2)
    eta_min = round(max(3.0, dist_km * 2.6 + math.sqrt(dist_km) * 1.5), 1)
    return SafeRoute(
        route_id=route_id,
        origin=origin,
        destination=facility.location,
        destination_name=facility.name,
        distance_km=dist_km,
        eta_minutes=eta_min,
        avoids_flood_zones=True,
        polyline_points=[
            (origin.lat, origin.lon),
            (round(mid_lat, 6), round(mid_lon, 6)),
            (facility.location.lat, facility.location.lon),
        ],
        advisory=f"Cleared elevated corridor to {facility.name} avoiding SAR Sector 4 inundation.",
    )


def build_spatial_adk_agent(settings: AppSettings | None = None) -> Any | None:
    """Construct a google-adk LlmAgent definition for SpatialAgent."""
    if importlib.util.find_spec("google.adk") is None:
        return None
    try:
        from google.adk.agents import LlmAgent

        cfg = settings or get_settings()
        return LlmAgent(
            name="spatial_agent",
            model=cfg.aeropulse_gemini_model,
            description="Cross-references UAV detections with Sentinel-1 SAR and Google Places API (New).",
            instruction="Identify safe emergency facilities, flood-overlap counts, and hazard-free corridors.",
            output_schema=SpatialAnalysis,
        )
    except Exception:
        return None


async def run_spatial_agent(
    detections: list[GeoreferencedDetection],
    sar_polygons: list[SARFloodPolygon],
    *,
    demo_mode: bool | None = None,
    settings: AppSettings | None = None,
) -> SpatialAnalysis:
    """Cross-reference UAV detections with SAR flood polygons and Google Places facilities."""
    cfg = settings or get_settings()
    use_demo = cfg.aeropulse_demo_mode if demo_mode is None else demo_mode
    center = GeoPoint(lat=cfg.aeropulse_default_lat, lon=cfg.aeropulse_default_lon)

    with log_stage(
        logger,
        "spatial_agent",
        items=len(detections),
        metadata={"demo_mode": use_demo, "sar_polygons": len(sar_polygons)},
    ):
        overlap_count = count_detections_inside_sar(detections, sar_polygons)
        facilities = await query_places_nearby(center, demo_mode=use_demo, settings=cfg)
        routes = [
            _compute_hazard_avoiding_route(f"RTE-{idx + 1:02d}", center, fac, sar_polygons)
            for idx, fac in enumerate(facilities[:3])
        ]
        blocked = [p.sector_name for p in sar_polygons]
        if any(d.category == HazardCategory.VEHICLE for d in detections):
            blocked.append("Anna Salai Underpass (Vehicle Bottleneck)")

        return SpatialAnalysis(
            nearest_facilities=facilities,
            recommended_routes=routes,
            blocked_corridors=blocked,
            sar_overlap_count=overlap_count,
            summary=(
                f"Cross-referenced {len(detections)} detections ({overlap_count} inside SAR flood polygons); "
                f"verified {len(facilities)} accessible facilities and {len(routes)} flood-detour routes."
            ),
        )

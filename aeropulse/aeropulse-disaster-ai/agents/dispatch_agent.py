"""DispatchAgent: Google Maps Routes API traffic-aware, hazard-avoiding deployment plans."""

from __future__ import annotations

import importlib.util
from typing import Any

import httpx
from core.config import AppSettings, get_settings
from core.logging import get_logger, log_stage
from core.schemas import (
    DamageAssessment,
    DispatchPlan,
    DispatchUnitOrder,
    GeoPoint,
    SafeRoute,
    SpatialAnalysis,
)
from core.security import HTTP_TIMEOUT_SECONDS, MAX_HTTP_PAYLOAD_BYTES, validate_payload_size
from data_ingestion.live_feeds import AsyncTTLCache

logger = get_logger("agents.dispatch_agent")

_ROUTES_CACHE = AsyncTTLCache(ttl_seconds=180)


async def compute_google_routes_eta(
    origin: GeoPoint,
    destination: GeoPoint,
    *,
    demo_mode: bool | None = None,
    settings: AppSettings | None = None,
    client: httpx.AsyncClient | None = None,
) -> tuple[float, float] | None:
    """Query Google Maps Routes API v2 for traffic-aware distance (km) and ETA (minutes)."""
    cfg = settings or get_settings()
    use_demo = cfg.aeropulse_demo_mode if demo_mode is None else demo_mode
    if use_demo or not cfg.has_maps_key():
        return None

    cache_key = (
        f"route:{origin.lat:.3f},{origin.lon:.3f}->{destination.lat:.3f},{destination.lon:.3f}"
    )
    cached = await _ROUTES_CACHE.get(cache_key)
    if isinstance(cached, tuple):
        return cached

    if cfg.google_maps_api_key is None:
        return None
    url = "https://routes.googleapis.com/directions/v2:computeRoutes"
    headers = {
        "Content-Type": "application/json",
        "X-Goog-Api-Key": cfg.google_maps_api_key.get_secret_value(),
        "X-Goog-FieldMask": "routes.duration,routes.distanceMeters",
    }
    body = {
        "origin": {"location": {"latLng": {"latitude": origin.lat, "longitude": origin.lon}}},
        "destination": {
            "location": {"latLng": {"latitude": destination.lat, "longitude": destination.lon}}
        },
        "travelMode": "DRIVE",
        "routingPreference": "TRAFFIC_AWARE",
    }
    try:
        owns_client = client is None
        http_client = client or httpx.AsyncClient(
            timeout=HTTP_TIMEOUT_SECONDS, follow_redirects=False
        )
        try:
            resp = await http_client.post(
                url, headers=headers, json=body, timeout=HTTP_TIMEOUT_SECONDS
            )
            resp.raise_for_status()
            validate_payload_size(resp.content, MAX_HTTP_PAYLOAD_BYTES)
            payload: dict[str, Any] = resp.json()
            routes = payload.get("routes", [])
            if routes:
                dist_km = round(float(routes[0].get("distanceMeters", 2000)) / 1000.0, 2)
                dur_str = str(routes[0].get("duration", "420s")).rstrip("s")
                eta_min = round(float(dur_str) / 60.0, 1)
                result = (dist_km, eta_min)
                await _ROUTES_CACHE.set(cache_key, result)
                return result
        finally:
            if owns_client:
                await http_client.aclose()
    except Exception as exc:
        logger.warning("routes_api_fallback", extra={"extra_fields": {"error": str(exc)}})
    return None


def build_dispatch_adk_agent(settings: AppSettings | None = None) -> Any | None:
    """Construct a google-adk LlmAgent definition for DispatchAgent."""
    if importlib.util.find_spec("google.adk") is None:
        return None
    try:
        from google.adk.agents import LlmAgent

        cfg = settings or get_settings()
        return LlmAgent(
            name="dispatch_agent",
            model=cfg.aeropulse_gemini_model,
            description="Generates explainable NDRF/SDRF/Medical dispatch plans using Routes API.",
            instruction="Assign emergency units to priority zones over hazard-avoiding routes.",
            output_schema=DispatchPlan,
        )
    except Exception:
        return None


async def run_dispatch_agent(
    incident_id: str,
    spatial: SpatialAnalysis,
    damage: DamageAssessment,
    *,
    demo_mode: bool | None = None,
    settings: AppSettings | None = None,
) -> DispatchPlan:
    """Generate explainable, traffic-aware unit dispatch orders and evacuation advisory."""
    cfg = settings or get_settings()
    use_demo = cfg.aeropulse_demo_mode if demo_mode is None else demo_mode

    with log_stage(
        logger,
        "dispatch_agent",
        items=len(damage.priority_zones),
        metadata={"incident_id": incident_id, "demo_mode": use_demo},
    ):
        routes: list[SafeRoute] = list(spatial.recommended_routes)
        if not use_demo and cfg.has_maps_key():
            for idx, route in enumerate(routes):
                live_eta = await compute_google_routes_eta(
                    route.origin, route.destination, demo_mode=False, settings=cfg
                )
                if live_eta is not None:
                    routes[idx] = route.model_copy(
                        update={"distance_km": live_eta[0], "eta_minutes": live_eta[1]}
                    )

        zone_1 = damage.priority_zones[0].sector_name if damage.priority_zones else "Sector 4"
        zone_2 = (
            damage.priority_zones[1].sector_name if len(damage.priority_zones) > 1 else "Sector 2"
        )
        route_1 = routes[0] if routes else None
        route_2 = routes[1] if len(routes) > 1 else route_1

        target_1 = route_1.destination if route_1 else GeoPoint(lat=13.0747, lon=80.2817)
        target_2 = route_2.destination if route_2 else GeoPoint(lat=13.0967, lon=80.2617)

        orders = [
            DispatchUnitOrder(
                unit_id="NDRF-BOAT-04",
                agency="NDRF",
                target_sector=zone_1,
                target_coords=target_1,
                assigned_route_id=route_1.route_id if route_1 else "RTE-01",
                priority=1,
                objective=(
                    f"Deploy inflatable rescue craft to {zone_1} for {damage.stranded_individuals_count} "
                    "stranded individuals; stage triage at Rajiv Gandhi Govt Hospital."
                ),
            ),
            DispatchUnitOrder(
                unit_id="AMB-MED-11",
                agency="Medical Ambulance",
                target_sector=zone_1,
                target_coords=target_1,
                assigned_route_id=route_1.route_id if route_1 else "RTE-01",
                priority=1,
                objective=(
                    f"Proceed via flood-detour corridor ({route_1.eta_minutes if route_1 else 7.5} min ETA) "
                    "to establish forward trauma stabilization."
                ),
            ),
            DispatchUnitOrder(
                unit_id="SDRF-CLEAR-02",
                agency="SDRF",
                target_sector=zone_2,
                target_coords=target_2,
                assigned_route_id=route_2.route_id if route_2 else "RTE-02",
                priority=2,
                objective=(
                    "Clear stalled vehicles along Anna Salai corridor and redirect evacuees to "
                    "Anna Centenary Relief Shelter."
                ),
            ),
            DispatchUnitOrder(
                unit_id="TNFRS-HAZ-07",
                agency="Fire & Rescue",
                target_sector="Manali Industrial & Substation Belt",
                target_coords=GeoPoint(lat=13.164, lon=80.262),
                assigned_route_id=routes[2].route_id if len(routes) > 2 else "RTE-03",
                priority=2,
                objective="Contain thermal hotspot near Manali industrial corridor and protect 110kV grid.",
            ),
        ]

        advisory_en = (
            f"URGENT EVACUATION ADVISORY ({damage.isro_dmsp_alert_tier}): Severe flooding confirmed in "
            f"{zone_1}. Avoid low-lying bridges and Anna Salai underpass. Proceed to Anna Centenary "
            "Relief Shelter or Rajiv Gandhi General Hospital via elevated eastern corridors."
        )

        return DispatchPlan(
            incident_id=incident_id,
            orders=orders,
            evacuation_advisory_en=advisory_en,
        )

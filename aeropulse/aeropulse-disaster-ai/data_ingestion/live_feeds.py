"""Async concurrent live hazard feed pollers (USGS, GDACS, NASA FIRMS) with TTL cache."""

from __future__ import annotations

import asyncio
import csv
import io
import time
from typing import Any

import httpx
from core.config import AppSettings, get_settings
from core.logging import get_logger, log_stage
from core.schemas import GeoPoint, LiveHazardEvent, SeverityLevel
from core.security import HTTP_TIMEOUT_SECONDS, MAX_HTTP_PAYLOAD_BYTES, validate_payload_size
from pydantic import BaseModel, Field

logger = get_logger("data_ingestion.live_feeds")


class _USGSGeometry(BaseModel):
    type: str
    coordinates: list[float] = Field(..., min_length=2)


class _USGSProperties(BaseModel):
    mag: float | None = None
    place: str = "Unknown region"
    time: int = 0
    url: str | None = None
    title: str = "Earthquake Event"


class _USGSFeature(BaseModel):
    id: str
    properties: _USGSProperties
    geometry: _USGSGeometry


class _USGSFeedPayload(BaseModel):
    type: str
    features: list[_USGSFeature] = Field(default_factory=list)


class _GDACSGeometry(BaseModel):
    type: str
    coordinates: list[Any] = Field(default_factory=list)


class _GDACSProperties(BaseModel):
    eventid: int | str = "0"
    eventtype: str = "FL"
    name: str = "GDACS Alert"
    alertlevel: str = "Orange"
    fromdate: str = ""
    url: dict[str, Any] | str | None = None


class _GDACSFeature(BaseModel):
    properties: _GDACSProperties
    geometry: _GDACSGeometry


class _GDACSFeedPayload(BaseModel):
    features: list[_GDACSFeature] = Field(default_factory=list)


class AsyncTTLCache:
    """In-memory async-safe TTL cache for external API responses."""

    def __init__(self, ttl_seconds: int = 300) -> None:
        self.ttl_seconds = ttl_seconds
        self._store: dict[str, tuple[float, Any]] = {}
        self._lock = asyncio.Lock()

    async def get(self, key: str) -> Any | None:
        async with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            expires_at, value = entry
            if time.monotonic() > expires_at:
                del self._store[key]
                return None
            return value

    async def set(self, key: str, value: Any) -> None:
        async with self._lock:
            self._store[key] = (time.monotonic() + self.ttl_seconds, value)


def _demo_usgs_events() -> list[LiveHazardEvent]:
    return [
        LiveHazardEvent(
            source="USGS",
            event_id="us-demo-2026-bayofbengal",
            title="M 4.8 - 64 km ESE of Chennai Offshore Fault",
            category="earthquake",
            severity=SeverityLevel.MODERATE,
            location=GeoPoint(lat=12.921, lon=80.842, alt_m=0.0),
            magnitude_or_frp=4.8,
            timestamp_utc="2026-12-01T02:15:00+00:00",
            url="https://earthquake.usgs.gov/",
        )
    ]


def _demo_gdacs_events() -> list[LiveHazardEvent]:
    return [
        LiveHazardEvent(
            source="GDACS",
            event_id="FL-2026-TN-001",
            title="Red Flood Alert - Adyar & Cooum Basin, Tamil Nadu",
            category="flood",
            severity=SeverityLevel.CRITICAL,
            location=GeoPoint(lat=13.016, lon=80.241, alt_m=0.0),
            magnitude_or_frp=None,
            timestamp_utc="2026-12-01T01:30:00+00:00",
            url="https://www.gdacs.org/",
        )
    ]


def _demo_firms_events() -> list[LiveHazardEvent]:
    return [
        LiveHazardEvent(
            source="NASA_FIRMS",
            event_id="FIRMS-VIIRS-2026-884",
            title="Active Thermal Anomaly - Manali Industrial Corridor",
            category="fire_hotspot",
            severity=SeverityLevel.HIGH,
            location=GeoPoint(lat=13.164, lon=80.262, alt_m=0.0),
            magnitude_or_frp=42.7,
            timestamp_utc="2026-12-01T03:05:00+00:00",
            url="https://firms.modaps.eosdis.nasa.gov/",
        )
    ]


class LiveFeedAggregator:
    """Concurrent async fetcher for USGS, GDACS, and NASA FIRMS with demo fallback."""

    def __init__(
        self,
        settings: AppSettings | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._external_client = client
        self.cache = AsyncTTLCache(ttl_seconds=self.settings.http_cache_ttl_seconds)

    async def _fetch_text(self, client: httpx.AsyncClient, url: str) -> str:
        response = await client.get(
            url, timeout=min(self.settings.http_timeout_seconds, HTTP_TIMEOUT_SECONDS)
        )
        response.raise_for_status()
        validate_payload_size(response.content, MAX_HTTP_PAYLOAD_BYTES)
        return response.text

    async def fetch_usgs(
        self, client: httpx.AsyncClient, demo_mode: bool = False
    ) -> list[LiveHazardEvent]:
        """Fetch and validate USGS Earthquake GeoJSON feed."""
        if demo_mode:
            return _demo_usgs_events()
        cached = await self.cache.get("usgs")
        if isinstance(cached, list):
            return cached
        try:
            raw_text = await self._fetch_text(client, self.settings.usgs_feed_url)
            payload = _USGSFeedPayload.model_validate_json(raw_text)
            events: list[LiveHazardEvent] = []
            for feat in payload.features[:10]:
                lon, lat = float(feat.geometry.coordinates[0]), float(feat.geometry.coordinates[1])
                mag = feat.properties.mag or 0.0
                sev = (
                    SeverityLevel.CRITICAL
                    if mag >= 6.5
                    else SeverityLevel.HIGH
                    if mag >= 5.5
                    else SeverityLevel.MODERATE
                )
                events.append(
                    LiveHazardEvent(
                        source="USGS",
                        event_id=feat.id,
                        title=feat.properties.title,
                        category="earthquake",
                        severity=sev,
                        location=GeoPoint(lat=lat, lon=lon, alt_m=0.0),
                        magnitude_or_frp=mag,
                        timestamp_utc=str(feat.properties.time),
                        url=feat.properties.url,
                    )
                )
            await self.cache.set("usgs", events)
            return events or _demo_usgs_events()
        except Exception as exc:
            logger.warning("usgs_feed_fallback", extra={"extra_fields": {"error": str(exc)}})
            return _demo_usgs_events()

    async def fetch_gdacs(
        self, client: httpx.AsyncClient, demo_mode: bool = False
    ) -> list[LiveHazardEvent]:
        """Fetch and validate GDACS disaster alerts."""
        if demo_mode:
            return _demo_gdacs_events()
        cached = await self.cache.get("gdacs")
        if isinstance(cached, list):
            return cached
        try:
            raw_text = await self._fetch_text(client, self.settings.gdacs_feed_url)
            payload = _GDACSFeedPayload.model_validate_json(raw_text)
            events: list[LiveHazardEvent] = []
            for feat in payload.features[:10]:
                coords = feat.geometry.coordinates
                if len(coords) < 2 or not isinstance(coords[0], (int, float)):
                    continue
                alert_lvl = feat.properties.alertlevel.lower()
                sev = (
                    SeverityLevel.CRITICAL
                    if alert_lvl == "red"
                    else SeverityLevel.HIGH
                    if alert_lvl == "orange"
                    else SeverityLevel.MODERATE
                )
                events.append(
                    LiveHazardEvent(
                        source="GDACS",
                        event_id=str(feat.properties.eventid),
                        title=feat.properties.name,
                        category=feat.properties.eventtype,
                        severity=sev,
                        location=GeoPoint(lat=float(coords[1]), lon=float(coords[0]), alt_m=0.0),
                        magnitude_or_frp=None,
                        timestamp_utc=feat.properties.fromdate or "2026-12-01T00:00:00+00:00",
                        url="https://www.gdacs.org/",
                    )
                )
            await self.cache.set("gdacs", events)
            return events or _demo_gdacs_events()
        except Exception as exc:
            logger.warning("gdacs_feed_fallback", extra={"extra_fields": {"error": str(exc)}})
            return _demo_gdacs_events()

    async def fetch_nasa_firms(
        self, client: httpx.AsyncClient, demo_mode: bool = False
    ) -> list[LiveHazardEvent]:
        """Fetch and validate NASA FIRMS VIIRS active fire hotspots."""
        if demo_mode or not self.settings.has_firms_key():
            return _demo_firms_events()
        cached = await self.cache.get("firms")
        if isinstance(cached, list):
            return cached
        if self.settings.nasa_firms_map_key is None:
            return _demo_firms_events()
        map_key = self.settings.nasa_firms_map_key.get_secret_value()
        url = (
            f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/{map_key}/"
            "VIIRS_SNPP_NRT/79,12,81,14/1"
        )
        try:
            raw_csv = await self._fetch_text(client, url)
            reader = csv.DictReader(io.StringIO(raw_csv))
            events: list[LiveHazardEvent] = []
            for idx, row in enumerate(reader):
                if idx >= 10:
                    break
                lat = float(row["latitude"])
                lon = float(row["longitude"])
                frp = float(row.get("frp") or 10.0)
                sev = SeverityLevel.CRITICAL if frp >= 50.0 else SeverityLevel.HIGH
                events.append(
                    LiveHazardEvent(
                        source="NASA_FIRMS",
                        event_id=f"FIRMS-{idx}-{row.get('acq_date', 'live')}",
                        title=f"VIIRS Thermal Hotspot (FRP {frp:.1f} MW)",
                        category="fire_hotspot",
                        severity=sev,
                        location=GeoPoint(lat=lat, lon=lon, alt_m=0.0),
                        magnitude_or_frp=frp,
                        timestamp_utc=f"{row.get('acq_date', '2026-12-01')}T00:00:00+00:00",
                        url="https://firms.modaps.eosdis.nasa.gov/",
                    )
                )
            await self.cache.set("firms", events)
            return events or _demo_firms_events()
        except Exception as exc:
            logger.warning("firms_feed_fallback", extra={"extra_fields": {"error": str(exc)}})
            return _demo_firms_events()

    async def fetch_all(self, demo_mode: bool | None = None) -> list[LiveHazardEvent]:
        """Concurrently fetch USGS, GDACS, and NASA FIRMS feeds."""
        use_demo = self.settings.aeropulse_demo_mode if demo_mode is None else demo_mode
        with log_stage(logger, "live_feeds_fetch", items=3, metadata={"demo_mode": use_demo}):
            if self._external_client is not None:
                usgs, gdacs, firms = await asyncio.gather(
                    self.fetch_usgs(self._external_client, demo_mode=use_demo),
                    self.fetch_gdacs(self._external_client, demo_mode=use_demo),
                    self.fetch_nasa_firms(self._external_client, demo_mode=use_demo),
                )
            else:
                async with httpx.AsyncClient(
                    timeout=min(self.settings.http_timeout_seconds, HTTP_TIMEOUT_SECONDS),
                    follow_redirects=False,
                ) as client:
                    usgs, gdacs, firms = await asyncio.gather(
                        self.fetch_usgs(client, demo_mode=use_demo),
                        self.fetch_gdacs(client, demo_mode=use_demo),
                        self.fetch_nasa_firms(client, demo_mode=use_demo),
                    )
            return [*usgs, *gdacs, *firms]

"""Application configuration validated via pydantic-settings."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class AppSettings(BaseSettings):
    """Typed environment settings with zero hardcoded secrets."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Runtime mode
    aeropulse_demo_mode: bool = Field(
        default=True,
        description="Run in deterministic offline demo mode when API keys are absent.",
    )
    aeropulse_log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    aeropulse_log_json: bool = True

    # Google Gemini & ADK
    gemini_api_key: SecretStr | None = Field(default=None)
    aeropulse_gemini_model: str = "gemini-3.8-flash"
    aeropulse_live_model: str = "gemini-3.8-live"
    aeropulse_live_translate_model: str = "gemini-3.5-live-translate-preview"

    # Google Cloud & Earth Engine
    google_cloud_project: str | None = Field(default=None)
    google_application_credentials: str | None = Field(default=None)
    aeropulse_ee_project: str | None = Field(default=None)

    # Google Maps Platform
    google_maps_api_key: SecretStr | None = Field(default=None)

    # Live hazard feeds
    nasa_firms_map_key: SecretStr | None = Field(default=None)
    usgs_feed_url: str = "https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/4.5_day.geojson"
    gdacs_feed_url: str = "https://www.gdacs.org/gdacsapi/api/events/geteventlist/MAP"
    http_cache_ttl_seconds: int = Field(default=300, ge=1)
    http_timeout_seconds: float = Field(default=10.0, gt=0.1)

    # Edge pipeline & streaming inference
    aeropulse_preferred_backend: Literal[
        "auto", "tensorrt", "coreml", "openvino", "onnxruntime"
    ] = "auto"
    aeropulse_video_stride: int = Field(default=3, ge=1)
    aeropulse_batch_size: int = Field(default=4, ge=1, le=32)
    aeropulse_input_width: int = Field(default=640, ge=64)
    aeropulse_input_height: int = Field(default=384, ge=64)
    aeropulse_confidence_threshold: float = Field(default=0.35, ge=0.0, le=1.0)

    # Default mission AOI (Chennai / Coastal Tamil Nadu ISRO DMSP scenario)
    aeropulse_default_lat: float = Field(default=13.0827, ge=-90.0, le=90.0)
    aeropulse_default_lon: float = Field(default=80.2707, ge=-180.0, le=180.0)
    aeropulse_default_aoi_radius_km: float = Field(default=25.0, gt=0.1)

    # Directories
    outputs_dir: Path = Field(default=Path("outputs"))

    def has_gemini_key(self) -> bool:
        """Return True if a non-empty Gemini API key is configured."""
        return self.gemini_api_key is not None and bool(
            self.gemini_api_key.get_secret_value().strip()
        )

    def has_maps_key(self) -> bool:
        """Return True if a non-empty Google Maps API key is configured."""
        return self.google_maps_api_key is not None and bool(
            self.google_maps_api_key.get_secret_value().strip()
        )

    def has_firms_key(self) -> bool:
        """Return True if a non-empty NASA FIRMS MAP key is configured."""
        return self.nasa_firms_map_key is not None and bool(
            self.nasa_firms_map_key.get_secret_value().strip()
        )


@lru_cache(maxsize=1)
def get_settings() -> AppSettings:
    """Return cached singleton settings instance."""
    return AppSettings()

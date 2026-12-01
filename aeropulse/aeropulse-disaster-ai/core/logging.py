"""JSON-formatted structured logging with stage latency and FPS telemetry."""

from __future__ import annotations

import json
import logging
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any


class JsonFormatter(logging.Formatter):
    """Formats log records as single-line JSON payloads."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        extra_fields = getattr(record, "extra_fields", None)
        if isinstance(extra_fields, dict):
            payload.update(extra_fields)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(level: str = "INFO", json_logs: bool = True) -> None:
    """Configure root logger for structured JSON or human-readable output."""
    root = logging.getLogger("aeropulse")
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    root.handlers.clear()
    handler = logging.StreamHandler(sys.stderr)
    if json_logs:
        handler.setFormatter(JsonFormatter())
    else:
        handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
    root.addHandler(handler)
    root.propagate = False


def get_logger(name: str) -> logging.Logger:
    """Return a child logger under the aeropulse namespace."""
    root = logging.getLogger("aeropulse")
    if not root.handlers:
        configure_logging()
    return logging.getLogger(f"aeropulse.{name}")


@dataclass
class StageTelemetry:
    """Captures execution duration, throughput (FPS), and custom metrics for a stage."""

    stage: str
    items_processed: int = 0
    duration_ms: float = 0.0
    fps: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@contextmanager
def log_stage(
    logger: logging.Logger,
    stage: str,
    *,
    items: int = 1,
    metadata: dict[str, Any] | None = None,
) -> Iterator[StageTelemetry]:
    """Context manager that logs structured latency and FPS telemetry upon exit."""
    telemetry = StageTelemetry(
        stage=stage,
        items_processed=items,
        metadata=dict(metadata) if metadata else {},
    )
    start = time.perf_counter()
    try:
        yield telemetry
    finally:
        elapsed_s = max(time.perf_counter() - start, 1e-6)
        telemetry.duration_ms = round(elapsed_s * 1000.0, 3)
        count = max(telemetry.items_processed, 0)
        telemetry.fps = round(count / elapsed_s, 2) if count > 0 else 0.0
        logger.info(
            "stage_completed",
            extra={
                "extra_fields": {
                    "stage": telemetry.stage,
                    "duration_ms": telemetry.duration_ms,
                    "items_processed": telemetry.items_processed,
                    "fps": telemetry.fps,
                    **telemetry.metadata,
                }
            },
        )

"""Security validation tests: path traversal, payload limits, XSS escaping, API headers."""

from __future__ import annotations

from pathlib import Path

import pytest
from api.main import create_app
from core.security import (
    SecurityValidationError,
    escape_html_text,
    safe_resolve_path,
    sanitize_filename,
    validate_payload_size,
)
from fastapi.testclient import TestClient


def test_sanitize_filename_blocks_traversal_and_bad_extensions() -> None:
    assert sanitize_filename("uav_flight_01.mp4") == "uav_flight_01.mp4"

    for bad_name in (
        "../secret.mp4",
        "..\\evil.mp4",
        "dir/sub.mp4",
        "bad\x00.mp4",
        "payload.exe",
        "",
    ):
        with pytest.raises(SecurityValidationError):
            sanitize_filename(bad_name)


def test_safe_resolve_path_blocks_escape(tmp_path: Path) -> None:
    inside = safe_resolve_path(tmp_path, "flight_01.mp4")
    assert inside.parent == tmp_path.resolve()

    for bad_rel in ("../../etc/passwd", "/abs/path.mp4", "bad\x00path"):
        with pytest.raises(SecurityValidationError):
            safe_resolve_path(tmp_path, bad_rel)


def test_payload_limit_and_xss_escaping() -> None:
    assert validate_payload_size(b"hello", max_bytes=10) == 5
    with pytest.raises(SecurityValidationError):
        validate_payload_size(b"x" * 20, max_bytes=10)

    escaped = escape_html_text('<script>alert("xss")</script>')
    assert "<script>" not in escaped
    assert "&lt;script&gt;" in escaped


def test_api_rejects_path_traversal_upload_and_sets_security_headers() -> None:
    client = TestClient(create_app())
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.headers["x-content-type-options"] == "nosniff"
    assert health.headers["x-frame-options"] == "DENY"

    resp = client.post(
        "/api/mission/run",
        files={"video": ("../../evil.mp4", b"not-real-video", "video/mp4")},
    )
    assert resp.status_code == 400

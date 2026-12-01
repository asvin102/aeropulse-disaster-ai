"""Security validation, path sanitization, payload limits, and HTML escaping."""

from __future__ import annotations

import html
import re
from pathlib import Path
from typing import Final

ALLOWED_MEDIA_EXTENSIONS: Final[frozenset[str]] = frozenset(
    {".mp4", ".avi", ".mov", ".mkv", ".wav", ".json", ".geojson", ".csv"}
)
MAX_HTTP_PAYLOAD_BYTES: Final[int] = 5 * 1024 * 1024  # 5 MiB cap on external API payloads
MAX_UPLOAD_BYTES: Final[int] = 100 * 1024 * 1024  # 100 MiB cap on uploaded UAV video/audio
HTTP_TIMEOUT_SECONDS: Final[float] = 10.0

_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


class SecurityValidationError(ValueError):
    """Raised when an untrusted path, filename, or external payload fails validation."""


def sanitize_filename(
    filename: str,
    allowed_extensions: frozenset[str] = ALLOWED_MEDIA_EXTENSIONS,
) -> str:
    """Validate and sanitize an untrusted upload filename, blocking path traversal."""
    if not filename or "\x00" in filename:
        raise SecurityValidationError("Empty or null-byte filename is rejected.")

    # Reject Windows/POSIX path separators or traversal components before stripping
    if ".." in filename or "/" in filename or "\\" in filename:
        raise SecurityValidationError(
            f"Path traversal or separator detected in filename: {filename!r}"
        )

    base = Path(filename).name.strip()
    if not base or base in {".", ".."}:
        raise SecurityValidationError("Invalid filename.")

    cleaned = _SAFE_FILENAME_RE.sub("_", base)
    ext = Path(cleaned).suffix.lower()
    if allowed_extensions and ext not in allowed_extensions:
        raise SecurityValidationError(
            f"Disallowed file extension {ext!r}. Allowed: {sorted(allowed_extensions)}"
        )
    return cleaned


def safe_resolve_path(base_dir: Path, untrusted_relative_path: str) -> Path:
    """Resolve a relative path inside base_dir, rejecting traversal or symlink escapes."""
    if not untrusted_relative_path or "\x00" in untrusted_relative_path:
        raise SecurityValidationError("Empty or null-byte path is rejected.")

    candidate_input = Path(untrusted_relative_path)
    if candidate_input.is_absolute():
        raise SecurityValidationError(
            f"Absolute paths are not permitted: {untrusted_relative_path!r}"
        )

    resolved_base = base_dir.resolve()
    resolved_target = (resolved_base / candidate_input).resolve()

    try:
        resolved_target.relative_to(resolved_base)
    except ValueError as exc:
        raise SecurityValidationError(
            f"Path escapes allowed base directory: {untrusted_relative_path!r}"
        ) from exc

    return resolved_target


def validate_payload_size(content: bytes | str, max_bytes: int = MAX_HTTP_PAYLOAD_BYTES) -> int:
    """Enforce maximum byte size on external HTTP responses or uploads."""
    size = len(content.encode("utf-8")) if isinstance(content, str) else len(content)
    if size > max_bytes:
        raise SecurityValidationError(
            f"Payload size {size} bytes exceeds limit of {max_bytes} bytes."
        )
    return size


def escape_html_text(value: str) -> str:
    """Escape untrusted strings for safe HTML rendering to prevent XSS."""
    return html.escape(value, quote=True)

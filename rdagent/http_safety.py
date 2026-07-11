"""Bounded HTTP helpers for small reference artifacts."""

from __future__ import annotations

from typing import Final

import requests

DEFAULT_REQUEST_TIMEOUT_SECONDS: Final = 30.0
DEFAULT_CHUNK_SIZE_BYTES: Final = 64 * 1024


class InvalidRequestConfigurationError(ValueError):
    """Raised when a request bound is invalid."""


class InvalidContentLengthError(ValueError):
    """Raised when a response declares an invalid length."""


class ResponseTooLargeError(ValueError):
    """Raised when a response exceeds its declared or observed byte limit."""


def bounded_get_bytes(
    url: str,
    *,
    max_bytes: int,
    timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS,
) -> bytes:
    """GET one resource with status, timeout, and decompressed-size enforcement."""
    if max_bytes <= 0:
        raise InvalidRequestConfigurationError
    if timeout_seconds <= 0:
        raise InvalidRequestConfigurationError

    with requests.get(url, timeout=timeout_seconds, stream=True) as response:
        response.raise_for_status()

        declared_length = response.headers.get("Content-Length")
        if declared_length is not None:
            try:
                declared_bytes = int(declared_length)
            except (TypeError, ValueError) as exc:
                raise InvalidContentLengthError from exc
            if declared_bytes < 0:
                raise InvalidContentLengthError
            if declared_bytes > max_bytes:
                raise ResponseTooLargeError

        payload = bytearray()
        for chunk in response.iter_content(chunk_size=DEFAULT_CHUNK_SIZE_BYTES):
            if not chunk:
                continue
            payload.extend(chunk)
            if len(payload) > max_bytes:
                raise ResponseTooLargeError

    return bytes(payload)

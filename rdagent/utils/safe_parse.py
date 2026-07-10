"""Safe parsers for structured text emitted by executed or generated code."""

from __future__ import annotations

import ast
from typing import Any


def literal_mapping(value: str) -> dict[str, Any]:
    """Parse a Python-literal mapping without evaluating expressions."""
    parsed = ast.literal_eval(value)
    if not isinstance(parsed, dict):
        message = "expected a mapping literal"
        raise TypeError(message)
    return parsed

"""Security controls for executing generated code outside a container."""

from __future__ import annotations


def require_unsafe_local_code_execution_opt_in(*, allowed: bool, opt_in_name: str) -> None:
    """Reject host execution unless the owning component explicitly opted in."""
    if allowed:
        return

    message = f"local execution of generated code requires {opt_in_name}=true"
    raise PermissionError(message)

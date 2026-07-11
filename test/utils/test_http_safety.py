import ast
import importlib.util
import warnings
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
HTTP_SAFETY_PATH = REPO_ROOT / "rdagent" / "http_safety.py"


class FakeResponse:
    def __init__(self, chunks: list[bytes], *, content_length: int | None = None) -> None:
        self._chunks = chunks
        self.headers: dict[str, str] = {}
        if content_length is not None:
            self.headers["Content-Length"] = str(content_length)
        self.raise_for_status_called = False
        self.closed = False

    def __enter__(self) -> "FakeResponse":  # noqa: PYI034
        return self

    def __exit__(self, *_args: object) -> None:
        self.closed = True

    def raise_for_status(self) -> None:
        self.raise_for_status_called = True

    def iter_content(self, *, chunk_size: int) -> Iterator[bytes]:
        assert chunk_size > 0
        yield from self._chunks


def _load_http_safety() -> ModuleType:
    spec = importlib.util.spec_from_file_location("rdagent_http_safety_test", HTTP_SAFETY_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_bounded_get_enforces_timeout_status_and_streaming(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _load_http_safety()
    response = FakeResponse([b"ab", b"", b"cd"], content_length=4)
    observed = SimpleNamespace(kwargs=None)

    def fake_get(_url: str, **kwargs: Any) -> FakeResponse:
        observed.kwargs = kwargs
        return response

    monkeypatch.setattr(module.requests, "get", fake_get)

    assert module.bounded_get_bytes("https://example.invalid/data", max_bytes=4) == b"abcd"
    assert observed.kwargs == {"timeout": 30.0, "stream": True}
    assert response.raise_for_status_called is True
    assert response.closed is True


@pytest.mark.parametrize(
    ("chunks", "content_length"),
    [
        ([b"abcd"], 4),
        ([b"ab", b"cd"], None),
    ],
)
def test_bounded_get_rejects_declared_and_streamed_overflow(
    monkeypatch: pytest.MonkeyPatch,
    chunks: list[bytes],
    content_length: int | None,
) -> None:
    module = _load_http_safety()
    response = FakeResponse(chunks, content_length=content_length)
    monkeypatch.setattr(module.requests, "get", lambda *_args, **_kwargs: response)

    with pytest.raises(module.ResponseTooLargeError):
        module.bounded_get_bytes("https://example.invalid/data", max_bytes=3)

    assert response.closed is True


def test_all_direct_requests_calls_have_explicit_timeouts() -> None:
    missing: list[str] = []
    for path in REPO_ROOT.rglob("*.py"):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                tree = ast.parse(path.read_text(encoding="utf-8"))
        except (SyntaxError, UnicodeDecodeError):
            continue
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "requests"
                and node.func.attr in {"get", "post", "head", "put", "patch", "delete", "request"}
                and not any(keyword.arg == "timeout" for keyword in node.keywords)
            ):
                missing.append(f"{path.relative_to(REPO_ROOT)}:{node.lineno}")  # noqa: PERF401

    assert missing == []

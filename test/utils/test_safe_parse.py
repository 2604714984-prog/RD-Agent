from pathlib import Path
from typing import Any

import pytest
from rdagent.utils.safe_parse import literal_mapping


@pytest.mark.offline
def test_literal_mapping_accepts_scalar_metrics() -> None:
    assert literal_mapping("{'score': 1.25, 'name': 'valid'}") == {
        "score": 1.25,
        "name": "valid",
    }


@pytest.mark.offline
def test_literal_mapping_rejects_expression_without_side_effect(tmp_path: Any) -> None:
    marker = tmp_path / "marker.txt"
    payload = (
        "{'score': (__import__('pathlib').Path(" + repr(str(marker))
        + ").write_text('executed') or 1)}"
    )

    with pytest.raises((ValueError, SyntaxError)):
        literal_mapping(payload)
    assert not marker.exists()


@pytest.mark.offline
def test_model_execution_defaults_to_container() -> None:
    source = Path("rdagent/components/coder/model_coder/conf.py").read_text(encoding="utf-8")
    assert 'env_type: Literal["docker", "conda"] = "docker"' in source
    assert "allow_unsafe_local_code_execution: bool = False" in source

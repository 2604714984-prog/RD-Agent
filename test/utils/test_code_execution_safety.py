from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import pandas as pd
import pytest
from rdagent.app.rl import conf as rl_conf
from rdagent.components.coder.data_science import conf as ds_conf
from rdagent.components.coder.factor_coder import config as factor_conf
from rdagent.components.coder.factor_coder import factor as factor_module
from rdagent.components.coder.finetune import conf as ft_conf
from rdagent.components.coder.model_coder import conf as model_conf
from rdagent.core.conf import RD_AGENT_SETTINGS
from rdagent.scenarios.rl.train import runner as rl_runner
from rdagent.utils import qlib as qlib_utils
from rdagent.utils.code_execution import require_unsafe_local_code_execution_opt_in

pytestmark = pytest.mark.offline

_POLICY_ENV_PREFIXES = (
    "MODEL_COSTEER_",
    "FACTOR_COSTEER_",
    "DS_CODER_COSTEER_",
    "FT_CODER_COSTEER_",
    "QLIB_FEATURE_VALIDATION_",
)


@pytest.fixture(autouse=True)
def _clear_execution_policy_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for prefix in _POLICY_ENV_PREFIXES:
        monkeypatch.delenv(f"{prefix}ENV_TYPE", raising=False)
        monkeypatch.delenv(f"{prefix}ALLOW_UNSAFE_LOCAL_CODE_EXECUTION", raising=False)
    monkeypatch.delenv("RL_ALLOW_UNSAFE_LOCAL_CODE_EXECUTION", raising=False)


class _FakeEnv:
    instances: ClassVar[list[_FakeEnv]] = []

    def __init__(self, conf: Any = None, *args: Any, **kwargs: Any) -> None:
        del args, kwargs
        self.conf = conf or SimpleNamespace(
            extra_volumes={},
            running_timeout_period=None,
            enable_cache=False,
        )
        self.prepared = False
        self.__class__.instances.append(self)

    def prepare(self) -> None:
        self.prepared = True


class _FakeWorkspace:
    def __init__(self) -> None:
        self.injected: dict[str, str] = {}

    def inject_files(self, **files: str) -> None:
        self.injected.update(files)

    def run(self, *, env: _FakeEnv, entry: str) -> SimpleNamespace:
        assert env.prepared
        assert entry == "python test_fea.py"
        return SimpleNamespace(exit_code=0)


def _set_policy(
    monkeypatch: pytest.MonkeyPatch,
    *,
    prefix: str,
    env_type: str,
    allowed: bool,
) -> None:
    monkeypatch.setenv(f"{prefix}ENV_TYPE", env_type)
    monkeypatch.setenv(f"{prefix}ALLOW_UNSAFE_LOCAL_CODE_EXECUTION", str(allowed).lower())


@pytest.mark.parametrize(
    ("settings_type", "prefix"),
    [
        (model_conf.ModelCoSTEERSettings, "MODEL_COSTEER_"),
        (factor_conf.FactorCoSTEERSettings, "FACTOR_COSTEER_"),
        (ds_conf.DSCoderCoSTEERSettings, "DS_CODER_COSTEER_"),
        (ft_conf.FTCoderCoSTEERSettings, "FT_CODER_COSTEER_"),
        (qlib_utils.QlibFeatureValidationSettings, "QLIB_FEATURE_VALIDATION_"),
    ],
)
def test_execution_policy_defaults_to_docker_and_binds_explicit_opt_in(
    monkeypatch: pytest.MonkeyPatch,
    settings_type: type,
    prefix: str,
) -> None:
    default = settings_type()
    assert default.env_type == "docker"
    assert default.allow_unsafe_local_code_execution is False

    _set_policy(monkeypatch, prefix=prefix, env_type="conda", allowed=True)
    opted_in = settings_type()
    assert opted_in.env_type == "conda"
    assert opted_in.allow_unsafe_local_code_execution is True


@pytest.mark.parametrize(
    ("prefix", "factory"),
    [
        ("MODEL_COSTEER_", model_conf.get_model_env),
        ("FACTOR_COSTEER_", factor_conf.get_factor_env),
        ("DS_CODER_COSTEER_", ds_conf.get_ds_env),
        ("FT_CODER_COSTEER_", ft_conf.get_ft_env),
        ("FT_CODER_COSTEER_", ft_conf.get_benchmark_env),
        ("QLIB_FEATURE_VALIDATION_", lambda: qlib_utils.validate_qlib_features(["$close"])),
    ],
)
def test_every_conda_factory_denies_without_second_opt_in(
    monkeypatch: pytest.MonkeyPatch,
    prefix: str,
    factory: Callable[[], Any],
) -> None:
    _set_policy(monkeypatch, prefix=prefix, env_type="conda", allowed=False)
    with pytest.raises(PermissionError, match=r"requires .*ALLOW_UNSAFE_LOCAL_CODE_EXECUTION=true"):
        factory()


def test_explicit_opt_in_reaches_each_local_factory(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    for prefix in _POLICY_ENV_PREFIXES:
        _set_policy(monkeypatch, prefix=prefix, env_type="conda", allowed=True)
    monkeypatch.setenv("CONDA_DEFAULT_ENV", "synthetic-audit")

    _FakeEnv.instances = []
    monkeypatch.setattr(model_conf, "QlibCondaEnv", _FakeEnv)
    monkeypatch.setattr(factor_conf, "LocalEnv", _FakeEnv)
    monkeypatch.setattr(ds_conf, "LocalEnv", _FakeEnv)
    monkeypatch.setattr(ft_conf, "FTCondaEnv", _FakeEnv)
    monkeypatch.setattr(ft_conf, "BenchmarkCondaEnv", _FakeEnv)
    monkeypatch.setattr(qlib_utils, "QlibCondaEnv", _FakeEnv)
    monkeypatch.setattr(ft_conf.FT_RD_SETTING, "file_path", tmp_path / "finetune")
    fake_workspace = _FakeWorkspace()
    monkeypatch.setattr(qlib_utils, "_TFW", fake_workspace)

    environments = [
        model_conf.get_model_env(),
        factor_conf.get_factor_env(),
        ds_conf.get_ds_env(),
        ft_conf.get_ft_env(),
        ft_conf.get_benchmark_env(),
    ]
    assert qlib_utils.validate_qlib_features(["$close"]) is True

    assert all(env.prepared for env in environments)
    assert len(_FakeEnv.instances) == len(environments) + 1
    assert "test_fea.py" in fake_workspace.injected


def test_default_factories_select_containers_without_local_constructors(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _FakeEnv.instances = []
    monkeypatch.setattr(model_conf, "QTDockerEnv", _FakeEnv)
    monkeypatch.setattr(factor_conf, "QTDockerEnv", _FakeEnv)
    monkeypatch.setattr(ds_conf, "DockerEnv", _FakeEnv)
    monkeypatch.setattr(ft_conf, "FTDockerEnv", _FakeEnv)
    monkeypatch.setattr(ft_conf, "BenchmarkDockerEnv", _FakeEnv)
    monkeypatch.setattr(qlib_utils, "QTDockerEnv", _FakeEnv)
    monkeypatch.setattr(ft_conf.FT_RD_SETTING, "file_path", tmp_path / "finetune")
    fake_workspace = _FakeWorkspace()
    monkeypatch.setattr(qlib_utils, "_TFW", fake_workspace)

    def unexpected_local_constructor(*args: Any, **kwargs: Any) -> None:
        del args, kwargs
        message = "a default execution path selected a local environment"
        raise AssertionError(message)

    monkeypatch.setattr(model_conf, "QlibCondaEnv", unexpected_local_constructor)
    monkeypatch.setattr(factor_conf, "LocalEnv", unexpected_local_constructor)
    monkeypatch.setattr(ds_conf, "LocalEnv", unexpected_local_constructor)
    monkeypatch.setattr(ft_conf, "FTCondaEnv", unexpected_local_constructor)
    monkeypatch.setattr(ft_conf, "BenchmarkCondaEnv", unexpected_local_constructor)
    monkeypatch.setattr(qlib_utils, "QlibCondaEnv", unexpected_local_constructor)

    environments = [
        model_conf.get_model_env(),
        factor_conf.get_factor_env(),
        ds_conf.get_ds_env(),
        ft_conf.get_ft_env(),
        ft_conf.get_benchmark_env(),
    ]
    assert qlib_utils.validate_qlib_features(["$close"]) is True

    assert all(env.prepared for env in environments)
    assert len(_FakeEnv.instances) == len(environments) + 1


def test_shared_guard_requires_explicit_opt_in() -> None:
    with pytest.raises(PermissionError, match="SYNTHETIC_OPT_IN=true"):
        require_unsafe_local_code_execution_opt_in(
            allowed=False,
            opt_in_name="SYNTHETIC_OPT_IN",
        )

    require_unsafe_local_code_execution_opt_in(
        allowed=True,
        opt_in_name="SYNTHETIC_OPT_IN",
    )


def test_rl_generated_code_policy_defaults_to_denied_and_binds_opt_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert rl_conf.RLPostTrainingPropSetting().allow_unsafe_local_code_execution is False
    monkeypatch.setenv("RL_ALLOW_UNSAFE_LOCAL_CODE_EXECUTION", "true")
    assert rl_conf.RLPostTrainingPropSetting().allow_unsafe_local_code_execution is True


def test_rl_runner_denies_generated_code_before_workspace_write(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(rl_runner.RL_RD_SETTING, "allow_unsafe_local_code_execution", False)
    monkeypatch.setenv("WORKSPACE", str(tmp_path))
    experiment = SimpleNamespace(
        experiment_workspace=SimpleNamespace(file_dict={"main.py": "raise AssertionError('must not run')"}),
        result=None,
    )

    with pytest.raises(PermissionError, match="RL_ALLOW_UNSAFE_LOCAL_CODE_EXECUTION=true"):
        rl_runner.RLPostTrainingRunner(SimpleNamespace()).develop(experiment)

    assert not (tmp_path / "code").exists()


def test_rl_runner_explicit_opt_in_uses_argv_without_shell(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(rl_runner.RL_RD_SETTING, "allow_unsafe_local_code_execution", True)
    monkeypatch.setenv("WORKSPACE", str(tmp_path))
    monkeypatch.setenv("OUTPUT_DIR", "")
    monkeypatch.setenv("GRADING_SERVER_URL", "")
    captured: dict[str, Any] = {}

    def fake_run(command: list[str], **kwargs: Any) -> SimpleNamespace:
        captured["command"] = command
        captured["kwargs"] = kwargs
        return SimpleNamespace(returncode=1, stdout="", stderr="")

    monkeypatch.setattr(rl_runner.subprocess, "run", fake_run)
    experiment = SimpleNamespace(
        experiment_workspace=SimpleNamespace(file_dict={"main.py": "print('synthetic')"}),
        result=None,
    )

    result = rl_runner.RLPostTrainingRunner(SimpleNamespace()).develop(experiment)

    assert captured["command"] == ["python", str(tmp_path / "code" / "main.py")]
    assert captured["kwargs"].get("shell", False) is False
    assert result.result["exit_code"] == 1


def _prepare_factor_workspace(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> factor_module.FactorFBWorkspace:
    monkeypatch.setattr(RD_AGENT_SETTINGS, "cache_with_pickle", False)
    source_data = tmp_path / "source_data"
    source_data.mkdir()
    monkeypatch.setattr(factor_module.FACTOR_COSTEER_SETTINGS, "data_folder_debug", str(source_data))

    task = factor_module.FactorTask(
        factor_name="synthetic",
        factor_description="synthetic",
        factor_formulation="synthetic",
        version=1,
    )
    workspace = factor_module.FactorFBWorkspace(target_task=task)
    workspace.workspace_path = tmp_path / "workspace"
    workspace.inject_files(**{"factor.py": "raise AssertionError('host execution was not expected')"})
    monkeypatch.setattr(factor_module.pd, "read_hdf", lambda _: pd.DataFrame({"value": [1.0]}))
    return workspace


def test_factor_workspace_defaults_to_container_without_host_subprocess(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    workspace = _prepare_factor_workspace(monkeypatch, tmp_path)
    monkeypatch.setattr(factor_module.FACTOR_COSTEER_SETTINGS, "env_type", "docker")
    monkeypatch.setattr(factor_module.FACTOR_COSTEER_SETTINGS, "allow_unsafe_local_code_execution", False)

    calls: list[dict[str, Any]] = []

    class FakeFactorDocker(_FakeEnv):
        def run(self, **kwargs: Any) -> SimpleNamespace:
            calls.append(kwargs)
            (Path(kwargs["local_path"]) / "result.h5").touch()
            return SimpleNamespace(exit_code=0, full_stdout="")

    def unexpected_host_execution(*args: Any, **kwargs: Any) -> bytes:
        del args, kwargs
        message = "host subprocess must not be used by the default path"
        raise AssertionError(message)

    monkeypatch.setattr(factor_module, "QTDockerEnv", FakeFactorDocker)
    monkeypatch.setattr(factor_module.subprocess, "check_output", unexpected_host_execution)

    feedback, frame = workspace.execute("Debug")

    assert "Execution succeeded" in feedback
    assert list(frame.columns) == ["value"]
    assert calls[0]["entry"] == "python factor.py"
    assert next(iter(calls[0]["running_extra_volume"].values()))["mode"] == "ro"


def test_factor_host_execution_is_denied_before_generated_code_runs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    marker = tmp_path / "denied-marker.txt"
    script = tmp_path / "factor.py"
    script.write_text(f"from pathlib import Path\nPath({str(marker)!r}).write_text('executed')\n")
    monkeypatch.setattr(factor_module.FACTOR_COSTEER_SETTINGS, "env_type", "conda")
    monkeypatch.setattr(factor_module.FACTOR_COSTEER_SETTINGS, "allow_unsafe_local_code_execution", False)
    monkeypatch.setattr(factor_module.FACTOR_COSTEER_SETTINGS, "python_bin", sys.executable)

    with pytest.raises(PermissionError):
        factor_module._execute_factor_code(  # noqa: SLF001
            execution_code_path=script,
            workspace_path=tmp_path,
            source_data_path=tmp_path,
            task_version=1,
        )

    assert not marker.exists()


def test_factor_explicit_host_opt_in_uses_argv_and_runs_generated_code(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    marker = tmp_path / "allowed-marker.txt"
    script = tmp_path / "factor.py"
    script.write_text(f"from pathlib import Path\nPath({str(marker)!r}).write_text('executed')\n")
    monkeypatch.setattr(factor_module.FACTOR_COSTEER_SETTINGS, "env_type", "conda")
    monkeypatch.setattr(factor_module.FACTOR_COSTEER_SETTINGS, "allow_unsafe_local_code_execution", True)
    monkeypatch.setattr(factor_module.FACTOR_COSTEER_SETTINGS, "python_bin", sys.executable)

    factor_module._execute_factor_code(  # noqa: SLF001
        execution_code_path=script,
        workspace_path=tmp_path,
        source_data_path=tmp_path,
        task_version=1,
    )

    assert marker.read_text() == "executed"


def test_factor_host_subprocess_receives_argv_without_shell(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    script = tmp_path / "factor.py"
    script.write_text("pass\n")
    monkeypatch.setattr(factor_module.FACTOR_COSTEER_SETTINGS, "env_type", "conda")
    monkeypatch.setattr(factor_module.FACTOR_COSTEER_SETTINGS, "allow_unsafe_local_code_execution", True)
    monkeypatch.setattr(factor_module.FACTOR_COSTEER_SETTINGS, "python_bin", "synthetic-python;touch-not-a-shell")
    captured: dict[str, Any] = {}

    def fake_check_output(command: list[str], **kwargs: Any) -> bytes:
        captured["command"] = command
        captured["kwargs"] = kwargs
        return b""

    monkeypatch.setattr(factor_module.subprocess, "check_output", fake_check_output)
    factor_module._execute_factor_code(  # noqa: SLF001
        execution_code_path=script,
        workspace_path=tmp_path,
        source_data_path=tmp_path,
        task_version=1,
    )

    assert captured["command"] == ["synthetic-python;touch-not-a-shell", str(script)]
    assert captured["kwargs"].get("shell", False) is False

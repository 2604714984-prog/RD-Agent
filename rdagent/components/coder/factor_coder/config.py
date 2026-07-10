import os
from typing import Literal, Optional

from pydantic_settings import SettingsConfigDict
from rdagent.components.coder.CoSTEER.config import CoSTEERSettings
from rdagent.utils.code_execution import require_unsafe_local_code_execution_opt_in
from rdagent.utils.env import CondaConf, Env, LocalEnv, QTDockerEnv


class FactorCoSTEERSettings(CoSTEERSettings):
    model_config = SettingsConfigDict(env_prefix="FACTOR_CoSTEER_")

    data_folder: str = "git_ignore_folder/factor_implementation_source_data"
    """Path to the folder containing financial data (default is fundamental data in Qlib)"""

    data_folder_debug: str = "git_ignore_folder/factor_implementation_source_data_debug"
    """Path to the folder containing partial financial data (for debugging)"""

    simple_background: bool = False
    """Whether to use simple background information for code feedback"""

    file_based_execution_timeout: int = 3600
    """Timeout in seconds for each factor implementation execution"""

    select_method: str = "random"
    """Method for the selection of factors implementation"""

    python_bin: str = "python"
    """Path to the host Python binary, used only after unsafe local execution is explicitly enabled."""

    env_type: Literal["docker", "conda"] = "docker"
    """Run generated factor code in a container unless local execution is explicitly selected."""

    allow_unsafe_local_code_execution: bool = False
    """Require a second explicit opt-in before generated factor code may run on the host."""


def get_factor_env(
    conf_type: Optional[str] = None,
    extra_volumes: dict = {},
    running_timeout_period: int = 600,
    enable_cache: Optional[bool] = None,
) -> Env:
    conf = FactorCoSTEERSettings()
    if conf.env_type == "docker":
        env = QTDockerEnv()
    elif conf.env_type == "conda":
        require_unsafe_local_code_execution_opt_in(
            allowed=conf.allow_unsafe_local_code_execution,
            opt_in_name="FACTOR_CoSTEER_ALLOW_UNSAFE_LOCAL_CODE_EXECUTION",
        )
        env = LocalEnv(conf=(CondaConf(conda_env_name=os.environ.get("CONDA_DEFAULT_ENV"))))
    else:
        message = f"Unknown env type: {conf.env_type}"
        raise ValueError(message)
    env.conf.extra_volumes = extra_volumes.copy()
    env.conf.running_timeout_period = running_timeout_period
    if enable_cache is not None:
        env.conf.enable_cache = enable_cache
    env.prepare()
    return env


FACTOR_COSTEER_SETTINGS = FactorCoSTEERSettings()

import importlib.metadata
import json
import platform
import sys

import docker
import requests
from packaging.requirements import Requirement
from rdagent.http_safety import bounded_get_bytes
from rdagent.log import rdagent_logger as logger

MAX_GITHUB_METADATA_BYTES = 1024 * 1024
MAX_REQUIREMENTS_BYTES = 2 * 1024 * 1024


class InvalidRequirementsMetadataError(ValueError):
    """Raised when GitHub requirements metadata has an invalid shape."""


def _requirements_download_url(metadata: bytes) -> str:
    files = json.loads(metadata.decode("utf-8"))
    if not isinstance(files, dict):
        raise InvalidRequirementsMetadataError
    file_url = files.get("download_url")
    if not isinstance(file_url, str) or not file_url:
        raise InvalidRequirementsMetadataError
    return file_url


def sys_info() -> None:
    """collect system related info"""
    method_list = [
        ["Name of current operating system: ", "system"],
        ["Processor architecture: ", "machine"],
        ["System, version, and hardware information: ", "platform"],
        ["Version number of the system: ", "version"],
    ]
    for method in method_list:
        logger.info(f"{method[0]}{getattr(platform, method[1])()}")


def python_info() -> None:
    """collect Python related info"""
    python_version = sys.version.replace("\n", " ")
    logger.info(f"Python version: {python_version}")


def docker_info() -> None:
    client = docker.from_env()
    containers = client.containers.list(all=True)
    if containers:
        containers.sort(key=lambda c: c.attrs["Created"])
        last_container = containers[-1]
        logger.info(f"Container ID: {last_container.id}")
        logger.info(f"Container Name: {last_container.name}")
        logger.info(f"Container Status: {last_container.status}")
        logger.info(f"Image ID used by the container: {last_container.image.id}")
        logger.info(f"Image tag used by the container: {last_container.image.tags}")
        logger.info(f"Container port mapping: {last_container.ports}")
        logger.info(f"Container Label: {last_container.labels}")
        logger.info(f"Startup Commands: {' '.join(client.containers.get(last_container.id).attrs['Config']['Cmd'])}")
    else:
        logger.info("No run containers.")


def rdagent_info() -> None:
    """collect rdagent related info"""
    current_version = importlib.metadata.version("rdagent")
    logger.info(f"RD-Agent version: {current_version}")
    api_url = "https://api.github.com/repos/microsoft/RD-Agent/contents/requirements.txt?ref=main"
    try:
        metadata = bounded_get_bytes(api_url, max_bytes=MAX_GITHUB_METADATA_BYTES)
        file_url = _requirements_download_url(metadata)
        requirements = bounded_get_bytes(file_url, max_bytes=MAX_REQUIREMENTS_BYTES)
        all_file_contents = requirements.decode("utf-8").splitlines()
    except (requests.RequestException, UnicodeError, ValueError) as exc:
        logger.warning(f"Failed to retrieve RD-Agent requirements: {exc}")
        return

    package_list = [
        item.split("#")[0].strip() for item in all_file_contents if item.strip() and not item.startswith("#")
    ]
    package_version_list = []
    for package in package_list:
        pkg = Requirement(package)
        version = importlib.metadata.version(pkg.name)
        package_version_list.append(f"{pkg.name}=={version}")
    logger.info(f"Package version: {package_version_list}")


def collect_info() -> None:
    """Prints information about the system and the installed packages."""
    sys_info()
    python_info()
    docker_info()
    rdagent_info()

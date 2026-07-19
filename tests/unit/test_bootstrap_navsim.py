import importlib.util
from pathlib import Path

import pytest

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPOSITORY_ROOT / "tools/setup/bootstrap_navsim.py"
SPEC = importlib.util.spec_from_file_location("e2e_bootstrap_navsim", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
bootstrap = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bootstrap)


def test_environment_names_extracts_directory_names() -> None:
    names = bootstrap.environment_names(
        {"envs": ["/opt/conda", "/home/user/.conda/envs/e2e-navsim"]}
    )

    assert names == {"conda", "e2e-navsim"}


def test_environment_names_rejects_invalid_conda_json() -> None:
    with pytest.raises(bootstrap.NavsimBootstrapError, match="'envs' list"):
        bootstrap.environment_names({"envs": "not-a-list"})


def test_conda_run_streams_child_output() -> None:
    command = bootstrap._conda_run("conda", "e2e-navsim", "python", "check.py")

    assert command == [
        "conda",
        "run",
        "--no-capture-output",
        "-n",
        "e2e-navsim",
        "python",
        "check.py",
    ]


def test_navsim_runtime_does_not_override_platform_torch() -> None:
    requirements = (
        REPOSITORY_ROOT / "configs/environment/navsim-runtime.txt"
    ).read_text(encoding="utf-8")
    package_lines = [
        line.strip().lower()
        for line in requirements.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]

    assert not any(line.startswith("torch==") for line in package_lines)
    assert not any(line.startswith("torchvision==") for line in package_lines)
    assert not any(line.startswith("diffusers") for line in package_lines)


def test_nuplan_download_is_versioned_and_hash_pinned() -> None:
    requirements = (
        REPOSITORY_ROOT / "configs/environment/navsim-runtime.txt"
    ).read_text(encoding="utf-8")

    assert "nuplan-devkit-v1.2" in requirements
    assert "#sha256=" in requirements
    assert "git+https://github.com/motional/nuplan-devkit" not in requirements


def test_setuptools_retains_pkg_resources_for_lightning() -> None:
    conda_spec = (
        REPOSITORY_ROOT / "configs/environment/navsim-cu121.yaml"
    ).read_text(encoding="utf-8")
    runtime = (
        REPOSITORY_ROOT / "configs/environment/navsim-runtime.txt"
    ).read_text(encoding="utf-8")

    assert "setuptools=80.9.0" in conda_spec
    assert "setuptools==80.9.0" in runtime

import importlib.util
from pathlib import Path

import pytest

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
BOOTSTRAP_PATH = REPOSITORY_ROOT / "tools/setup/bootstrap.py"
SPEC = importlib.util.spec_from_file_location("e2e_bootstrap", BOOTSTRAP_PATH)
assert SPEC is not None and SPEC.loader is not None
bootstrap = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bootstrap)


def test_environment_names_extracts_directory_names() -> None:
    names = bootstrap.environment_names(
        {"envs": ["/opt/conda", "/home/user/.conda/envs/e2e-platform"]}
    )

    assert names == {"conda", "e2e-platform"}


def test_environment_names_rejects_invalid_conda_json() -> None:
    with pytest.raises(bootstrap.BootstrapError, match="'envs' list"):
        bootstrap.environment_names({"envs": "not-a-list"})


def test_conda_run_streams_child_output() -> None:
    command = bootstrap._conda_run("conda", "e2e-platform", "python", "-m", "pytest")

    assert command == [
        "conda",
        "run",
        "--no-capture-output",
        "-n",
        "e2e-platform",
        "python",
        "-m",
        "pytest",
    ]

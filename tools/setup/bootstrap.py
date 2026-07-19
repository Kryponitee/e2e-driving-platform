#!/usr/bin/env python3
"""Prepare or validate the platform Conda environment with visible progress."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENVIRONMENT = "e2e-platform"


class BootstrapError(RuntimeError):
    """Raised for an actionable onboarding failure."""


def _log(message: str) -> None:
    print(f"[e2e-bootstrap] {message}", flush=True)


def _display_command(command: list[str]) -> str:
    return shlex.join(command)


def _run(
    command: list[str],
    *,
    environment: dict[str, str],
    capture_output: bool = False,
) -> subprocess.CompletedProcess[str]:
    _log(f"$ {_display_command(command)}")
    return subprocess.run(
        command,
        cwd=REPOSITORY_ROOT,
        env=environment,
        check=True,
        text=True,
        capture_output=capture_output,
    )


def environment_names(payload: dict[str, Any]) -> set[str]:
    """Return environment directory names from ``conda env list --json`` output."""

    environments = payload.get("envs")
    if not isinstance(environments, list):
        raise BootstrapError("conda env list JSON does not contain an 'envs' list")
    return {Path(path).name for path in environments if isinstance(path, str)}


def _find_conda() -> str:
    conda = shutil.which("conda")
    if conda is None:
        raise BootstrapError(
            "Conda was not found on PATH. Install Miniconda/Anaconda, open a new shell, "
            "and rerun this command."
        )
    return conda


def _confirm_creation(environment_name: str, *, assume_yes: bool) -> None:
    if assume_yes:
        return
    if not sys.stdin.isatty():
        raise BootstrapError(
            f"Conda environment {environment_name!r} is missing. Rerun with --yes to "
            "create it non-interactively."
        )
    answer = input(
        f"[e2e-bootstrap] Environment {environment_name!r} is missing. Create it now? [y/N] "
    )
    if answer.strip().lower() not in {"y", "yes"}:
        raise BootstrapError("environment creation was not confirmed")


def _conda_run(conda: str, environment_name: str, *arguments: str) -> list[str]:
    return [
        conda,
        "run",
        "--no-capture-output",
        "-n",
        environment_name,
        *arguments,
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--environment", default=DEFAULT_ENVIRONMENT)
    parser.add_argument(
        "--yes",
        action="store_true",
        help="create a missing environment without an interactive confirmation",
    )
    parser.add_argument(
        "--skip-tests",
        action="store_true",
        help="validate the environment but skip the repository test suite",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        _log(f"repository: {REPOSITORY_ROOT}")
        if not (REPOSITORY_ROOT / "pyproject.toml").is_file():
            raise BootstrapError("run the bootstrap from a complete platform checkout")

        conda = _find_conda()
        base_environment = os.environ.copy()
        base_environment["CONDA_SOLVER"] = "classic"
        _log("step 1/4: inspecting Conda")
        version = _run(
            [conda, "--version"],
            environment=base_environment,
            capture_output=True,
        )
        _log(version.stdout.strip())
        listed = _run(
            [conda, "env", "list", "--json"],
            environment=base_environment,
            capture_output=True,
        )
        if listed.stderr.strip():
            _log(f"Conda warning: {listed.stderr.strip()}")
        names = environment_names(json.loads(listed.stdout))

        if args.environment in names:
            _log(
                f"step 2/4: reusing existing environment {args.environment!r}; "
                "no packages will be changed"
            )
        else:
            _log(f"step 2/4: environment {args.environment!r} is missing")
            _confirm_creation(args.environment, assume_yes=args.yes)
            _run(
                [
                    conda,
                    "env",
                    "create",
                    "--name",
                    args.environment,
                    "--file",
                    str(REPOSITORY_ROOT / "configs/environment/platform-cu121.yaml"),
                ],
                environment=base_environment,
            )
            _run(
                _conda_run(
                    conda,
                    args.environment,
                    "python",
                    "-m",
                    "pip",
                    "install",
                    "--requirement",
                    str(REPOSITORY_ROOT / "configs/environment/torch-cu121.txt"),
                ),
                environment=base_environment,
            )
            _run(
                _conda_run(
                    conda,
                    args.environment,
                    "python",
                    "-m",
                    "pip",
                    "install",
                    "-e",
                    ".[dev]",
                ),
                environment=base_environment,
            )

        runtime_environment = base_environment.copy()
        current_pythonpath = runtime_environment.get("PYTHONPATH")
        source_root = str(REPOSITORY_ROOT / "src")
        runtime_environment["PYTHONPATH"] = (
            source_root
            if not current_pythonpath
            else os.pathsep.join((source_root, current_pythonpath))
        )
        _log("step 3/4: validating Python, PyTorch, CUDA, and visible GPUs")
        _run(
            _conda_run(
                conda,
                args.environment,
                "python",
                "tools/setup/check_torch_environment.py",
                "--skip-gpu-math",
            ),
            environment=runtime_environment,
        )

        if args.skip_tests:
            _log("step 4/4: repository tests skipped by request")
        else:
            _log("step 4/4: running repository tests with live output")
            _run(
                _conda_run(
                    conda,
                    args.environment,
                    "python",
                    "-m",
                    "pytest",
                ),
                environment=runtime_environment,
            )
        _log("PASSED: platform environment and repository are ready")
        return 0
    except (BootstrapError, json.JSONDecodeError, subprocess.CalledProcessError) as error:
        print(f"[e2e-bootstrap] FAILED: {error}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

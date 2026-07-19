#!/usr/bin/env python3
"""Create or validate the independent e2e-navsim Conda environment."""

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
DEFAULT_ENVIRONMENT = "e2e-navsim"
DEFAULT_UPSTREAM_ROOT = (
    REPOSITORY_ROOT / "third_party/checkouts/DiffusionDrive-official"
)
PINNED_UPSTREAM_COMMIT = "9b52ed0ec06b073d82d6f392ab084c7b301c8681"


class NavsimBootstrapError(RuntimeError):
    """Raised for an actionable NAVSIM onboarding failure."""


def _log(message: str) -> None:
    print(f"[navsim-bootstrap] {message}", flush=True)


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
    environments = payload.get("envs")
    if not isinstance(environments, list):
        raise NavsimBootstrapError("conda env list JSON does not contain an 'envs' list")
    return {Path(path).name for path in environments if isinstance(path, str)}


def _find_executable(name: str) -> str:
    executable = shutil.which(name)
    if executable is None:
        raise NavsimBootstrapError(
            f"{name} was not found on PATH. Install it, open a new shell, and rerun."
        )
    return executable


def _confirm_creation(environment_name: str, *, assume_yes: bool) -> None:
    if assume_yes:
        return
    if not sys.stdin.isatty():
        raise NavsimBootstrapError(
            f"Conda environment {environment_name!r} is missing. Rerun with --yes "
            "to create it non-interactively."
        )
    answer = input(
        f"[navsim-bootstrap] Environment {environment_name!r} is missing. "
        "Create and install it now? [y/N] "
    )
    if answer.strip().lower() not in {"y", "yes"}:
        raise NavsimBootstrapError("environment creation was not confirmed")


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
        "--upstream-root",
        type=Path,
        default=DEFAULT_UPSTREAM_ROOT,
        help="pinned checkout providing NAVSIM v1 source code",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="create a missing environment without interactive confirmation",
    )
    parser.add_argument(
        "--skip-tests",
        action="store_true",
        help="validate imports but skip the repository test suite",
    )
    parser.add_argument(
        "--repair",
        action="store_true",
        help="resume dependency installation in an existing e2e-navsim environment",
    )
    parser.add_argument(
        "--require-gpu",
        action="store_true",
        help="also require at least one visible CUDA GPU",
    )
    return parser.parse_args()


def _prepare_upstream(
    upstream_root: Path,
    *,
    environment: dict[str, str],
) -> Path:
    upstream_root = upstream_root.expanduser().resolve()
    if upstream_root == DEFAULT_UPSTREAM_ROOT.resolve():
        _log("step 2/6: synchronizing the repository-owned pinned NAVSIM checkout")
        _run(
            ["bash", "tools/setup/sync_diffusiondrive.sh"],
            environment=environment,
        )
    else:
        _log(f"step 2/6: validating custom upstream checkout {upstream_root}")

    if not (upstream_root / "navsim").is_dir():
        raise NavsimBootstrapError(
            f"upstream root is not a complete NAVSIM checkout: {upstream_root}"
        )
    if (upstream_root / ".git").is_dir():
        head = _run(
            ["git", "-C", str(upstream_root), "rev-parse", "HEAD"],
            environment=environment,
            capture_output=True,
        ).stdout.strip()
    else:
        marker = upstream_root / ".e2e-pinned-commit"
        if not marker.is_file():
            raise NavsimBootstrapError(
                f"upstream root has no Git metadata or revision marker: {upstream_root}"
            )
        head = marker.read_text(encoding="utf-8").strip()
    if head != PINNED_UPSTREAM_COMMIT:
        raise NavsimBootstrapError(
            f"expected upstream commit {PINNED_UPSTREAM_COMMIT}, got {head}"
        )
    return upstream_root


def main() -> int:
    args = parse_args()
    try:
        if not (REPOSITORY_ROOT / "pyproject.toml").is_file():
            raise NavsimBootstrapError("run from a complete platform checkout")

        conda = _find_executable("conda")
        _find_executable("git")
        _find_executable("bash")
        base_environment = os.environ.copy()
        base_environment["CONDA_SOLVER"] = "classic"

        _log(f"repository: {REPOSITORY_ROOT}")
        _log("step 1/6: inspecting Conda")
        version = _run([conda, "--version"], environment=base_environment, capture_output=True)
        _log(version.stdout.strip())

        upstream_root = _prepare_upstream(
            args.upstream_root,
            environment=base_environment,
        )

        listed = _run(
            [conda, "env", "list", "--json"],
            environment=base_environment,
            capture_output=True,
        )
        names = environment_names(json.loads(listed.stdout))
        environment_created = args.environment not in names
        if not environment_created:
            _log(
                f"step 3/6: reusing existing environment {args.environment!r}; "
                + (
                    "repair was explicitly requested"
                    if args.repair
                    else "no packages will be changed"
                )
            )
        else:
            _log(f"step 3/6: environment {args.environment!r} is missing")
            _confirm_creation(args.environment, assume_yes=args.yes)
            _run(
                [
                    conda,
                    "env",
                    "create",
                    "--name",
                    args.environment,
                    "--file",
                    str(REPOSITORY_ROOT / "configs/environment/navsim-cu121.yaml"),
                ],
                environment=base_environment,
            )
        if environment_created or args.repair:
            _log("step 4/6: installing the shared PyTorch/CUDA baseline")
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
            _log("step 5/6: installing NAVSIM data and evaluation dependencies")
            _run(
                _conda_run(
                    conda,
                    args.environment,
                    "python",
                    "-m",
                    "pip",
                    "install",
                    "--requirement",
                    str(REPOSITORY_ROOT / "configs/environment/navsim-runtime.txt"),
                ),
                environment=base_environment,
            )
        else:
            _log("step 4/6: shared PyTorch/CUDA installation skipped")
            _log("step 5/6: NAVSIM dependency installation skipped")

        _log("step 6/6: checking pinned imports and repository compatibility")
        check_command = _conda_run(
            conda,
            args.environment,
            "python",
            "tools/setup/check_navsim_environment.py",
            "--upstream-root",
            str(upstream_root),
        )
        if args.require_gpu:
            check_command.append("--require-gpu")
        _run(check_command, environment=base_environment)

        if args.skip_tests:
            _log("repository tests skipped by request")
        else:
            _log("running repository tests with live output")
            runtime_environment = base_environment.copy()
            runtime_environment["PYTHONPATH"] = os.pathsep.join(
                (str(REPOSITORY_ROOT / "src"), str(REPOSITORY_ROOT))
            )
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

        _log(
            "PASSED: e2e-navsim is independent, importable, and ready for NAVSIM work"
        )
        return 0
    except (
        NavsimBootstrapError,
        json.JSONDecodeError,
        subprocess.CalledProcessError,
    ) as error:
        print(f"[navsim-bootstrap] FAILED: {error}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

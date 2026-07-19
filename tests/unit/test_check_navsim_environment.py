import importlib.util
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPOSITORY_ROOT / "tools/setup/check_navsim_environment.py"
SPEC = importlib.util.spec_from_file_location("e2e_check_navsim", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
check = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(check)


def test_version_without_build_suffix() -> None:
    assert check._version_without_build("2.5.1+cu121") == "2.5.1"
    assert check._version_without_build("2.5.1") == "2.5.1"


def test_navsim_checker_and_manifest_use_same_commit() -> None:
    manifest = (
        REPOSITORY_ROOT / "third_party/manifests/diffusiondrive.yaml"
    ).read_text(encoding="utf-8")

    assert f"commit: {check.PINNED_UPSTREAM_COMMIT}" in manifest
    assert check.PINNED_UPSTREAM_COMMIT == bootstrap_commit()


def bootstrap_commit() -> str:
    bootstrap_path = REPOSITORY_ROOT / "tools/setup/bootstrap_navsim.py"
    bootstrap_spec = importlib.util.spec_from_file_location(
        "e2e_bootstrap_navsim_for_commit", bootstrap_path
    )
    assert bootstrap_spec is not None and bootstrap_spec.loader is not None
    bootstrap = importlib.util.module_from_spec(bootstrap_spec)
    bootstrap_spec.loader.exec_module(bootstrap)
    return bootstrap.PINNED_UPSTREAM_COMMIT


def test_git_head_accepts_verified_archive_marker(tmp_path: Path) -> None:
    (tmp_path / ".e2e-pinned-commit").write_text(
        check.PINNED_UPSTREAM_COMMIT + "\n", encoding="utf-8"
    )

    assert check._git_head(tmp_path) == check.PINNED_UPSTREAM_COMMIT

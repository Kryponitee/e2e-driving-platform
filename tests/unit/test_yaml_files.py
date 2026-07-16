from pathlib import Path

import yaml

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
YAML_ROOTS = (
    REPOSITORY_ROOT / ".github",
    REPOSITORY_ROOT / "configs",
    REPOSITORY_ROOT / "experiments",
    REPOSITORY_ROOT / "third_party",
)


def test_repository_yaml_files_are_valid() -> None:
    yaml_files = sorted(
        path
        for root in YAML_ROOTS
        for pattern in ("*.yaml", "*.yml")
        for path in root.rglob(pattern)
    )

    assert yaml_files
    for yaml_file in yaml_files:
        with yaml_file.open(encoding="utf-8") as stream:
            yaml.safe_load(stream)

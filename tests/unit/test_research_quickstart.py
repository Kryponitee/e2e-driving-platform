import importlib.util
from pathlib import Path

import pytest

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPOSITORY_ROOT / "tools/navsim/run_research_quickstart.py"
SPEC = importlib.util.spec_from_file_location("research_quickstart", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
research_quickstart = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(research_quickstart)


def test_prepare_output_directory_creates_new_directory(tmp_path: Path) -> None:
    output = tmp_path / "new-run"

    result = research_quickstart.prepare_output_directory(output)

    assert result == output.resolve()
    assert output.is_dir()


def test_prepare_output_directory_accepts_empty_directory(tmp_path: Path) -> None:
    output = tmp_path / "empty-run"
    output.mkdir()

    result = research_quickstart.prepare_output_directory(output)

    assert result == output.resolve()


def test_prepare_output_directory_rejects_nonempty_directory(tmp_path: Path) -> None:
    output = tmp_path / "existing-run"
    output.mkdir()
    (output / "result.json").write_text("{}", encoding="utf-8")

    with pytest.raises(
        research_quickstart.ResearchQuickstartError,
        match="choose a new run name",
    ):
        research_quickstart.prepare_output_directory(output)

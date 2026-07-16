import csv
import json
from pathlib import Path

from e2e.evaluation.reproducibility import summarize_pdm_runs

FIELDNAMES = ["", "token", "valid", "ego_progress", "score"]


def _write_run(
    root: Path,
    name: str,
    *,
    score: float,
) -> tuple[str, Path, Path]:
    csv_path = root / f"{name}.csv"
    metadata_path = root / f"{name}.json"
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerow(
            {
                "": "0",
                "token": "scene-a",
                "valid": "True",
                "ego_progress": "0.5",
                "score": str(score),
            }
        )
        writer.writerow(
            {
                "": "1",
                "token": "average",
                "valid": "True",
                "ego_progress": "0.5",
                "score": str(score),
            }
        )
    metadata_path.write_text(
        json.dumps(
            {
                "seed": 2026,
                "elapsed_seconds": 1.5,
                "peak_cuda_memory_allocated_bytes": 100,
                "peak_cuda_memory_reserved_bytes": 200,
            }
        ),
        encoding="utf-8",
    )
    return name, csv_path, metadata_path


def test_identical_runs_are_reproducible(tmp_path: Path) -> None:
    runs = [
        _write_run(tmp_path, "repeat-1", score=0.8),
        _write_run(tmp_path, "repeat-2", score=0.8),
    ]

    summary = summarize_pdm_runs(runs)

    assert summary["reproducible_within_tolerance"]
    assert summary["max_absolute_metric_difference"] == 0.0
    assert summary["runs"][0]["valid_scenarios"] == 1


def test_metric_difference_is_reported(tmp_path: Path) -> None:
    runs = [
        _write_run(tmp_path, "repeat-1", score=0.8),
        _write_run(tmp_path, "repeat-2", score=0.81),
    ]

    summary = summarize_pdm_runs(runs, tolerance=0.001)

    assert not summary["reproducible_within_tolerance"]
    assert summary["max_absolute_metric_difference"] > 0.009

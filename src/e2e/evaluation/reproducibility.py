"""Summaries and reproducibility comparisons for NAVSIM PDM CSV files."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

NON_METRIC_COLUMNS = {"", "token", "valid"}


def _read_pdm_csv(csv_path: Path) -> tuple[list[dict[str, str]], dict[str, str]]:
    with csv_path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))

    if not rows:
        raise ValueError(f"PDM CSV has no rows: {csv_path}")

    average_rows = [row for row in rows if row.get("token") == "average"]
    if len(average_rows) != 1:
        raise ValueError(f"PDM CSV must contain exactly one average row: {csv_path}")

    scenario_rows = [row for row in rows if row.get("token") != "average"]
    return scenario_rows, average_rows[0]


def _read_runtime_metadata(metadata_path: Path) -> dict[str, Any]:
    return json.loads(metadata_path.read_text(encoding="utf-8"))


def _numeric_metrics(row: dict[str, str]) -> dict[str, float]:
    return {
        key: float(value)
        for key, value in row.items()
        if key not in NON_METRIC_COLUMNS and value not in ("", None)
    }


def summarize_pdm_runs(
    runs: list[tuple[str, Path, Path]],
    *,
    tolerance: float = 0.0,
) -> dict[str, Any]:
    """Summarize repeated PDM runs and compare scenario-level numeric metrics."""

    if not runs:
        raise ValueError("At least one run is required")

    run_summaries: list[dict[str, Any]] = []
    metric_snapshots: list[dict[str, dict[str, float]]] = []

    for label, csv_path, metadata_path in runs:
        scenario_rows, average_row = _read_pdm_csv(csv_path)
        runtime = _read_runtime_metadata(metadata_path)
        scenarios = {
            row["token"]: _numeric_metrics(row)
            for row in scenario_rows
            if row.get("token")
        }
        metric_snapshots.append(scenarios)
        run_summaries.append(
            {
                "label": label,
                "csv": str(csv_path),
                "runtime_metadata": str(metadata_path),
                "scenario_count": len(scenario_rows),
                "valid_scenarios": sum(
                    row.get("valid", "").lower() == "true" for row in scenario_rows
                ),
                "average_metrics": _numeric_metrics(average_row),
                "elapsed_seconds": runtime["elapsed_seconds"],
                "peak_cuda_memory_allocated_bytes": runtime[
                    "peak_cuda_memory_allocated_bytes"
                ],
                "peak_cuda_memory_reserved_bytes": runtime[
                    "peak_cuda_memory_reserved_bytes"
                ],
                "seed": runtime["seed"],
            }
        )

    reference = metric_snapshots[0]
    max_absolute_difference = 0.0
    identical_tokens = True
    for snapshot in metric_snapshots[1:]:
        if snapshot.keys() != reference.keys():
            identical_tokens = False
            continue
        for token, reference_metrics in reference.items():
            candidate_metrics = snapshot[token]
            if candidate_metrics.keys() != reference_metrics.keys():
                identical_tokens = False
                continue
            for metric_name, reference_value in reference_metrics.items():
                difference = abs(candidate_metrics[metric_name] - reference_value)
                max_absolute_difference = max(max_absolute_difference, difference)

    return {
        "run_count": len(runs),
        "scenario_count": len(reference),
        "identical_tokens": identical_tokens,
        "max_absolute_metric_difference": max_absolute_difference,
        "reproducible_within_tolerance": (
            identical_tokens and max_absolute_difference <= tolerance
        ),
        "tolerance": tolerance,
        "runs": run_summaries,
    }

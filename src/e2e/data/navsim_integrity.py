"""Read-only integrity checks for NAVSIM dataset layouts."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

NAVSIM_REQUIRED_CAMERAS = (
    "CAM_B0",
    "CAM_F0",
    "CAM_L0",
    "CAM_L1",
    "CAM_L2",
    "CAM_R0",
    "CAM_R1",
    "CAM_R2",
)
NAVSIM_LIDAR_DIRECTORY = "MergedPointCloud"


@dataclass
class IntegrityReport:
    """Structured result returned by a NAVSIM integrity check."""

    passed: bool = True
    split: str = "mini"
    counts: dict[str, int] = field(default_factory=dict)
    paths: dict[str, str] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def add_error(self, message: str) -> None:
        self.passed = False
        self.errors.append(message)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _record_file(
    report: IntegrityReport,
    name: str,
    path: Path | None,
    *,
    required: bool,
) -> None:
    if path is None:
        if required:
            report.add_error(f"{name} path was not provided")
        return

    report.paths[name] = str(path)
    if not path.is_file():
        report.add_error(f"{name} file does not exist: {path}")
    elif path.stat().st_size == 0:
        report.add_error(f"{name} file is empty: {path}")


def check_navsim_dataset(
    *,
    data_root: Path,
    map_root: Path,
    split: str = "mini",
    expected_logs: int | None = None,
    expected_sensor_scenarios: int | None = None,
    checkpoint: Path | None = None,
    anchors: Path | None = None,
    require_assets: bool = False,
) -> IntegrityReport:
    """Validate a NAVSIM dataset, map directory, and optional model assets."""

    data_root = data_root.expanduser().resolve()
    map_root = map_root.expanduser().resolve()
    report = IntegrityReport(split=split)
    report.paths.update(data_root=str(data_root), map_root=str(map_root))

    log_root = data_root / "navsim_logs" / split
    sensor_root = data_root / "sensor_blobs" / split
    report.paths.update(log_root=str(log_root), sensor_root=str(sensor_root))

    if not log_root.is_dir():
        report.add_error(f"NAVSIM log directory does not exist: {log_root}")
        log_files: list[Path] = []
    else:
        log_files = sorted(log_root.glob("*.pkl"))

    if not sensor_root.is_dir():
        report.add_error(f"NAVSIM sensor directory does not exist: {sensor_root}")
        sensor_scenarios: list[Path] = []
    else:
        sensor_scenarios = sorted(path for path in sensor_root.iterdir() if path.is_dir())

    report.counts["log_files"] = len(log_files)
    report.counts["sensor_scenarios"] = len(sensor_scenarios)

    empty_log_files = [path.name for path in log_files if path.stat().st_size == 0]
    report.counts["empty_log_files"] = len(empty_log_files)
    if empty_log_files:
        report.add_error("Empty NAVSIM log files: " + ", ".join(empty_log_files[:10]))

    if expected_logs is not None and len(log_files) != expected_logs:
        report.add_error(f"Expected {expected_logs} log files, found {len(log_files)}")
    if (
        expected_sensor_scenarios is not None
        and len(sensor_scenarios) != expected_sensor_scenarios
    ):
        report.add_error(
            f"Expected {expected_sensor_scenarios} sensor scenarios, "
            f"found {len(sensor_scenarios)}"
        )

    log_names = {path.stem for path in log_files}
    sensor_names = {path.name for path in sensor_scenarios}
    missing_sensor_scenarios = sorted(log_names - sensor_names)
    sensor_scenarios_without_logs = sorted(sensor_names - log_names)
    if missing_sensor_scenarios:
        report.add_error(
            "Logs without sensor scenarios: " + ", ".join(missing_sensor_scenarios[:10])
        )
    if sensor_scenarios_without_logs:
        report.add_error(
            "Sensor scenarios without logs: " + ", ".join(sensor_scenarios_without_logs[:10])
        )

    incomplete_scenarios: list[str] = []
    empty_sensor_components: list[str] = []
    for scenario_path in sensor_scenarios:
        missing_components: list[str] = []
        for component in (*NAVSIM_REQUIRED_CAMERAS, NAVSIM_LIDAR_DIRECTORY):
            component_path = scenario_path / component
            if not component_path.is_dir():
                missing_components.append(component)
            elif not any(path.is_file() for path in component_path.rglob("*")):
                empty_sensor_components.append(f"{scenario_path.name}: {component}")
        if missing_components:
            incomplete_scenarios.append(
                f"{scenario_path.name}: {', '.join(missing_components)}"
            )

    report.counts["incomplete_sensor_scenarios"] = len(incomplete_scenarios)
    report.counts["empty_sensor_components"] = len(empty_sensor_components)
    if incomplete_scenarios:
        report.add_error(
            "Sensor scenarios with missing components: "
            + "; ".join(incomplete_scenarios[:10])
        )
    if empty_sensor_components:
        report.add_error(
            "Empty sensor component directories: "
            + "; ".join(empty_sensor_components[:10])
        )

    map_metadata = map_root / "nuplan-maps-v1.0.json"
    report.paths["map_metadata"] = str(map_metadata)
    if not map_metadata.is_file():
        report.add_error(
            "nuPlan map root must directly contain nuplan-maps-v1.0.json: "
            f"{map_metadata}"
        )

    _record_file(report, "checkpoint", checkpoint, required=require_assets)
    _record_file(report, "anchors", anchors, required=require_assets)
    return report

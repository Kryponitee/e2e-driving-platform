from pathlib import Path

from e2e.data.navsim_integrity import NAVSIM_REQUIRED_CAMERAS, check_navsim_dataset


def _build_navsim_fixture(root: Path, scenario_names: tuple[str, ...]) -> tuple[Path, Path]:
    data_root = root / "navsim"
    log_root = data_root / "navsim_logs/mini"
    sensor_root = data_root / "sensor_blobs/mini"
    map_root = root / "maps/nuplan-maps-v1.0"
    log_root.mkdir(parents=True)
    sensor_root.mkdir(parents=True)
    map_root.mkdir(parents=True)
    (map_root / "nuplan-maps-v1.0.json").write_text("{}", encoding="utf-8")

    for scenario_name in scenario_names:
        (log_root / f"{scenario_name}.pkl").write_bytes(b"log")
        scenario_root = sensor_root / scenario_name
        for camera in NAVSIM_REQUIRED_CAMERAS:
            (scenario_root / camera).mkdir(parents=True)
            (scenario_root / camera / "frame.jpg").write_bytes(b"image")
        lidar_root = scenario_root / "MergedPointCloud"
        lidar_root.mkdir()
        (lidar_root / "frame.pcd").write_bytes(b"point-cloud")

    return data_root, map_root


def test_complete_navsim_layout_passes(tmp_path: Path) -> None:
    data_root, map_root = _build_navsim_fixture(tmp_path, ("scene-a", "scene-b"))
    checkpoint = tmp_path / "checkpoint.pth"
    anchors = tmp_path / "anchors.npy"
    checkpoint.write_bytes(b"checkpoint")
    anchors.write_bytes(b"anchors")

    report = check_navsim_dataset(
        data_root=data_root,
        map_root=map_root,
        expected_logs=2,
        expected_sensor_scenarios=2,
        checkpoint=checkpoint,
        anchors=anchors,
        require_assets=True,
    )

    assert report.passed
    assert report.counts == {
        "log_files": 2,
        "sensor_scenarios": 2,
        "empty_log_files": 0,
        "incomplete_sensor_scenarios": 0,
        "empty_sensor_components": 0,
    }


def test_missing_camera_and_sensor_scenario_fail(tmp_path: Path) -> None:
    data_root, map_root = _build_navsim_fixture(tmp_path, ("scene-a",))
    (data_root / "navsim_logs/mini/scene-b.pkl").write_bytes(b"log")
    missing_camera = data_root / "sensor_blobs/mini/scene-a/CAM_F0"
    (missing_camera / "frame.jpg").unlink()
    missing_camera.rmdir()

    report = check_navsim_dataset(
        data_root=data_root,
        map_root=map_root,
        expected_logs=2,
        expected_sensor_scenarios=2,
    )

    assert not report.passed
    assert report.counts["incomplete_sensor_scenarios"] == 1
    assert any("scene-b" in error for error in report.errors)
    assert any("CAM_F0" in error for error in report.errors)


def test_empty_log_and_sensor_component_fail(tmp_path: Path) -> None:
    data_root, map_root = _build_navsim_fixture(tmp_path, ("scene-a",))
    (data_root / "navsim_logs/mini/scene-a.pkl").write_bytes(b"")
    (data_root / "sensor_blobs/mini/scene-a/CAM_B0/frame.jpg").unlink()

    report = check_navsim_dataset(
        data_root=data_root,
        map_root=map_root,
        expected_logs=1,
        expected_sensor_scenarios=1,
    )

    assert not report.passed
    assert report.counts["empty_log_files"] == 1
    assert report.counts["empty_sensor_components"] == 1

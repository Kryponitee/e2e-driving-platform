from pathlib import Path

import yaml

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def test_diffusiondrive_sync_matches_manifest() -> None:
    manifest_path = REPOSITORY_ROOT / "third_party/manifests/diffusiondrive.yaml"
    script_path = REPOSITORY_ROOT / "tools/setup/sync_diffusiondrive.sh"

    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    script = script_path.read_text(encoding="utf-8")

    assert f'DIFFUSIONDRIVE_REPOSITORY="{manifest["repository"]}"' in script
    assert f'DIFFUSIONDRIVE_COMMIT="{manifest["commit"]}"' in script
    assert manifest["checkout_path"].endswith("DiffusionDrive-official")
    assert 'SYNC_FETCH:-0' in script
    assert 'cat-file -e "${DIFFUSIONDRIVE_COMMIT}^{commit}"' in script
    assert "DIFFUSIONDRIVE_ARCHIVE_SHA256=" in script
    assert ".e2e-pinned-commit" in script
    assert "GIT_CLONE_TIMEOUT:-60" in script

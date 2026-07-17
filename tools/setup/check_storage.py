#!/usr/bin/env python3
"""Validate external dataset and experiment artifact storage."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from e2e.storage import check_storage, storage_spec_from_mapping


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Machine-local storage YAML")
    parser.add_argument(
        "--create",
        action="store_true",
        help="Create only the artifact root and configured managed subdirectories",
    )
    parser.add_argument("--output", help="Optional JSON report path")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config_path = Path(args.config).expanduser().resolve()
    with config_path.open(encoding="utf-8") as stream:
        raw_config = yaml.safe_load(stream)
    if not isinstance(raw_config, dict):
        raise ValueError("storage config must contain a YAML mapping")

    report = check_storage(storage_spec_from_mapping(raw_config), create=args.create)
    serialized = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        output_path = Path(args.output).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())

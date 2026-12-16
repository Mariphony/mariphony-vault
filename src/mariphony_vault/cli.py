"""Command-line interface for mariphony-vault public dataset connectors."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from mariphony_vault.datasets.connectors import (
    DatasetId,
    download_dataset_asset,
    list_datasets,
    resolve_asset_url,
)


def build_parser() -> argparse.ArgumentParser:
    """Build the ``mariphony-vault`` CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="mariphony-vault",
        description="Mariphony Vault CLI for public ocean sound datasets and HMD tools.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("datasets", help="List supported public ocean acoustic datasets.")

    fetch = sub.add_parser("fetch", help="Resolve or download a public dataset asset.")
    fetch.add_argument(
        "dataset",
        choices=[d.value for d in DatasetId],
        help="Public dataset identifier.",
    )
    fetch.add_argument("asset_path", help="Relative object path inside the dataset archive.")
    fetch.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(".mariphony_cache"),
        help="Local cache directory.",
    )
    fetch.add_argument("--sha256", default=None, help="Optional expected SHA-256 hex digest.")
    fetch.add_argument(
        "--live",
        action="store_true",
        help="Perform live HTTPS download (default prints resolved URL dry-run).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``mariphony-vault`` command-line tool."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "datasets":
        payload = [d.model_dump(mode="json") for d in list_datasets()]
        print(json.dumps(payload, indent=2))
        return 0

    dataset_id = DatasetId(args.dataset)
    url = resolve_asset_url(dataset_id, args.asset_path)
    if not args.live:
        print(
            json.dumps(
                {
                    "mode": "dry-run",
                    "dataset": dataset_id.value,
                    "url": url,
                    "hint": "Pass --live to stream-download into cache.",
                },
                indent=2,
            )
        )
        return 0

    result = download_dataset_asset(
        dataset_id,
        args.asset_path,
        args.cache_dir,
        expected_sha256=args.sha256,
    )
    print(result.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

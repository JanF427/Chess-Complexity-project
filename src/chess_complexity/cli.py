"""Stable command-line surface for current and planned project workflows."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Sequence

from chess_complexity.config import ConfigError, load_config, validate_config


PLANNED_COMMANDS = {
    "extract-features": "Phase 3: data and feature pipeline",
    "train": "Phases 4-6: leakage-safe modeling and baseline reproduction",
    "search-fens": "Phase 8: high-risk position search",
    "predict-fen": "Phase 8: single-FEN inference",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="chess-complexity",
        description="Chess complexity and move-error risk workflows.",
    )
    parser.add_argument(
        "--config",
        default="configs/default.toml",
        help="TOML configuration path relative to the project root.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser(
        "workflow-status", help="Show which roadmap workflows are implemented."
    )

    validate_parser = subparsers.add_parser(
        "validate-config", help="Validate configuration without loading the dataset."
    )
    validate_parser.add_argument(
        "--require-data",
        action="store_true",
        help="Also require the configured dataset file to exist.",
    )

    subparsers.add_parser(
        "init-results", help="Create the configured generated-output directories."
    )
    subparsers.add_parser(
        "extract-features", help="Reserved for the Phase 3 feature workflow."
    )
    subparsers.add_parser("train", help="Reserved for model training and evaluation.")
    subparsers.add_parser(
        "search-fens", help="Reserved for high-risk FEN search."
    )
    predict_parser = subparsers.add_parser(
        "predict-fen", help="Reserved for single-position scoring."
    )
    predict_parser.add_argument("--fen", required=True, help="Position in FEN notation.")
    predict_parser.add_argument(
        "--clock-seconds", type=float, help="Optional side-to-move clock value."
    )
    return parser


def _print_workflow_status() -> None:
    print("Implemented:")
    print("  validate-config  validate typed TOML and structural invariants")
    print("  init-results     create canonical generated-output directories")
    print("Planned:")
    for command, phase in PLANNED_COMMANDS.items():
        print(f"  {command:<17}{phase}")


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "workflow-status":
        _print_workflow_status()
        return 0

    try:
        config = load_config(Path(args.config))
        if args.command == "validate-config":
            validate_config(config, require_data=args.require_data)
            print(f"Configuration valid: {config.source_file}")
            print(f"Dataset: {config.paths.data_csv}")
            print(f"Games: {config.sample_games} ({config.split.total_games} split total)")
            print(f"CPL bands: {', '.join(band.name for band in config.targets.bands)}")
            return 0
        if args.command == "init-results":
            config.paths.create_output_directories()
            for directory in config.paths.output_directories:
                print(directory)
            return 0
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    phase = PLANNED_COMMANDS[args.command]
    print(
        f"'{args.command}' is scaffolded but not implemented yet ({phase}).",
        file=sys.stderr,
    )
    return 2

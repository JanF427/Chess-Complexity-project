"""Stable command-line surface for current and planned project workflows."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from chess_complexity.checkpoints import (
    CheckpointCompatibilityError,
    create_checkpoint,
    load_checkpoint,
)
from chess_complexity.config import ConfigError, load_config, validate_config
from chess_complexity.modeling.training import TrainingContractError, train_checkpoint

PLANNED_COMMANDS = {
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
    extract_parser = subparsers.add_parser(
        "extract-features", help="Create or reuse a validated feature checkpoint."
    )
    extract_parser.add_argument("--sample-games", type=int, help="Override sampled game count.")
    extract_parser.add_argument(
        "--sampling-mode", choices=("random", "first"),
        help="Override random or first-games sampling for this checkpoint.",
    )
    extract_parser.add_argument(
        "--reuse-checkpoint", type=Path,
        help="Load this exact compatible checkpoint instead of extracting features.",
    )
    train_parser = subparsers.add_parser("train", help="Train leakage-safe models from a checkpoint.")
    train_parser.add_argument("--checkpoint", type=Path, required=True, help="Exact compatible feature checkpoint directory.")
    train_parser.add_argument("--model", choices=("hist-gradient-boosting",), default="hist-gradient-boosting")
    train_parser.add_argument("--split-game-ids", type=Path, help="Existing compatible game split CSV.")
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
    print("  extract-features create or reload a validated feature checkpoint")
    print("  train            fit, calibrate, evaluate, and save HistGradientBoosting models")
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
        if args.command == "extract-features":
            if args.sample_games is not None and args.sample_games <= 0:
                raise ConfigError("--sample-games must be positive.")
            random_sample = None
            if args.sampling_mode is not None:
                random_sample = args.sampling_mode == "random"
            if args.reuse_checkpoint is not None:
                frame = load_checkpoint(
                    args.reuse_checkpoint, config,
                    games=args.sample_games, random_sample=random_sample,
                )
                print(f"Reused compatible checkpoint: {args.reuse_checkpoint.resolve()}")
                print(f"Games: {frame['game_id'].nunique()} | rows: {len(frame)}")
                return 0
            directory = create_checkpoint(config, games=args.sample_games, random_sample=random_sample)
            print(f"Created feature checkpoint: {directory}")
            return 0
        if args.command == "train":
            if args.model != config.model.family:
                raise ConfigError(
                    f"--model {args.model!r} does not match configured model.family {config.model.family!r}."
                )
            directory = train_checkpoint(args.checkpoint, config, split_file=args.split_game_ids)
            print(f"Completed model run: {directory}")
            return 0
    except (ConfigError, CheckpointCompatibilityError, TrainingContractError) as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    phase = PLANNED_COMMANDS[args.command]
    print(
        f"'{args.command}' is scaffolded but not implemented yet ({phase}).",
        file=sys.stderr,
    )
    return 2

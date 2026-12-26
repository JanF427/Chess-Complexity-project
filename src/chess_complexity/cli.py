"""Stable command-line surface for current and planned project workflows."""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from chess_complexity.checkpoints import (
    CheckpointCompatibilityError,
    create_checkpoint,
    load_checkpoint,
)
from chess_complexity.config import ConfigError, load_config, validate_config
from chess_complexity.inference import predict_fen, search_checkpoint
from chess_complexity.modeling.training import (
    CLASSIFICATION_STRATEGIES,
    MODEL_FAMILIES,
    TrainingContractError,
    benchmark_baselines,
    benchmark_classification_strategies,
    train_checkpoint,
)
from chess_complexity.modeling.tuning import benchmark_tuning_methods, tune_lightgbm


def explain_models(*args, **kwargs):
    """Keep the optional SHAP dependency out of unrelated CLI commands."""
    try:
        from chess_complexity.reporting.shap import explain_models as run_explanations
    except ImportError as exc:
        raise TrainingContractError("explain-models requires the project's CPU extras (including SHAP).") from exc
    return run_explanations(*args, **kwargs)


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
    train_parser.add_argument("--feature-extension", type=Path,
                              help="Completed Maia sidecar to join after exact key validation.")
    train_parser.add_argument("--model", choices=MODEL_FAMILIES, help="Override configured baseline family.")
    train_parser.add_argument(
        "--classification-strategy", choices=CLASSIFICATION_STRATEGIES,
        help="Override configured multiclass or one-vs-rest classification strategy.",
    )
    train_parser.add_argument("--split-game-ids", type=Path, help="Existing compatible game split CSV.")
    train_parser.add_argument("--automl", choices=("flaml",), help="Run the supported FLAML T-05 search instead of fixed training.")
    train_parser.add_argument("--time-budget-minutes", type=float, help="Total FLAML search budget in minutes.")
    train_parser.add_argument("--outer-split-game-ids", type=Path, help="Saved T-04a outer split required by FLAML.")
    train_parser.add_argument("--inner-split-game-ids", type=Path, help="Saved T-04b inner split required by FLAML.")
    tuning_parser = subparsers.add_parser(
        "benchmark-tuning-methods", help="Compare FLAML CFO and random LightGBM tuning on saved T-05 folds.",
    )
    tuning_parser.add_argument("--checkpoint", type=Path, required=True, help="Exact compatible feature checkpoint directory.")
    tuning_parser.add_argument("--outer-split-game-ids", type=Path, required=True, help="Saved T-04a outer split CSV.")
    tuning_parser.add_argument("--inner-split-game-ids", type=Path, required=True, help="Saved T-04b inner split CSV.")
    tuning_parser.add_argument("--tuning-fold-game-ids", type=Path, required=True, help="Saved T-05 seed-45 tuning-fold CSV.")
    tuning_parser.add_argument("--time-budget-minutes", type=float, default=120.0, help="Must be 120 minutes of search.")
    benchmark_parser = subparsers.add_parser("benchmark-baselines", help="Compare fixed CPU baseline model families.")
    benchmark_parser.add_argument("--checkpoint", type=Path, required=True, help="Exact compatible feature checkpoint directory.")
    benchmark_parser.add_argument("--split-game-ids", type=Path, help="Existing compatible game split CSV.")
    benchmark_parser.add_argument("--models", choices=MODEL_FAMILIES, nargs="+", default=list(MODEL_FAMILIES))
    benchmark_parser.add_argument("--time-budget-minutes", type=float, required=True)
    strategy_parser = subparsers.add_parser(
        "benchmark-classification-strategies",
        help="Compare LightGBM multiclass and one-vs-rest strategies on an inner game split.",
    )
    strategy_parser.add_argument("--checkpoint", type=Path, required=True, help="Exact compatible feature checkpoint directory.")
    strategy_parser.add_argument("--outer-split-game-ids", type=Path, required=True, help="Exact T-04a outer game split CSV.")
    strategy_parser.add_argument("--time-budget-minutes", type=float, required=True)
    strategy_parser.add_argument("--preparation-budget-minutes", type=float, default=5.0)
    explain_parser = subparsers.add_parser(
        "explain-models", help="Create a bounded TreeSHAP report for one or two compatible LightGBM runs, including Maia.",
    )
    explain_parser.add_argument("--model-runs", type=Path, nargs="+", required=True, metavar="RUN")
    explain_parser.add_argument("--feature-extension", type=Path,
                                help="Relocate the same sealed Maia feature cache recorded by the model.")
    explain_parser.add_argument("--checkpoint", type=Path, required=True,
                                help="Exact compatible checkpoint used by the selected model runs.")
    explain_parser.add_argument("--sample-size", type=int, default=1000)
    explain_parser.add_argument("--sample-seed", type=int, default=46)
    explain_parser.add_argument("--time-budget-minutes", type=float, default=20.0)
    explain_parser.add_argument("--worker-threads", type=int, default=12)
    search_parser = subparsers.add_parser("search-fens", help="Rank risky positions in a compatible checkpoint.")
    search_parser.add_argument("--model-run", type=Path, required=True, help="Completed saved model-run directory.")
    search_parser.add_argument("--checkpoint", type=Path, required=True, help="Exact checkpoint used by the model run.")
    search_parser.add_argument("--split", choices=("train", "calibration", "test"), required=True)
    search_parser.add_argument("--top-n", type=int, default=20, help="Rows retained for each ranking (default: 20).")
    search_parser.add_argument("--max-games", type=int, default=100, help="Maximum split games to search (default: 100).")
    predict_parser = subparsers.add_parser(
        "predict-fen", help="Score a supplied chess position."
    )
    predict_parser.add_argument("--model-run", type=Path, required=True, help="Completed saved model-run directory.")
    predict_parser.add_argument("--checkpoint", type=Path, help="Exact checkpoint used by the model run, when relocated.")
    predict_parser.add_argument("--fen", required=True, help="Position in FEN notation.")
    predict_parser.add_argument(
        "--clock-seconds", type=float, help="Optional side-to-move clock value."
    )
    predict_parser.add_argument("--time-control", help="Clock time control, for example 180+2.")
    predict_parser.add_argument("--mover-rating", type=float)
    predict_parser.add_argument("--opponent-rating", type=float)
    predict_parser.add_argument("--preceding-fens", nargs="*", help=(
        "Consecutive FENs for both players, oldest first, ending before the current position. "
        "Supply twice the requested history length for same-player history."
    ))
    predict_parser.add_argument("--allow-history-padding", action="store_true")
    predict_parser.add_argument("--maia-weights", type=Path, help="Relocated pinned Maia weights.")
    predict_parser.add_argument("--scored-row", type=Path, help=(
        "CSV header and one precomputed Maia/Stockfish row matching --fen. "
        "Supply any required pre-move clock separately."
    ))
    search_parser.add_argument("--feature-extension", type=Path)
    for command in ("extract-maia-features", "benchmark-maia", "extract-maia-stockfish-features"):
        sub = subparsers.add_parser(command)
        sub.add_argument("--checkpoint", type=Path, required=True)
        sub.add_argument("--feature-extension", type=Path, required=True)
        sub.add_argument("--time-budget-minutes", type=float, required=True)
        if command == "extract-maia-features":
            sub.add_argument("--baseline-run", type=Path, required=True)
            sub.add_argument("--outer-split-game-ids", type=Path, required=True)
            sub.add_argument("--maia-weights", type=Path, required=True)
            sub.add_argument("--full", action="store_true", help="All saved inner games; default is pilot games.")
            sub.add_argument("--batch-size", type=int, default=128)
        elif command == "benchmark-maia":
            sub.add_argument("--output", type=Path, required=True)
            sub.add_argument("--bootstrap-repeats", type=int, default=500)
        else:
            sub.add_argument("--maia-extension", type=Path, required=True)
            sub.add_argument("--engine", type=Path, required=True)
            sub.add_argument("--nodes", type=int, default=500_000)
            sub.add_argument("--policy-mass", type=float, default=0.95,
                             help="Cumulative Maia probability to evaluate (1 evaluates all legal moves).")
            sub.add_argument("--workers", type=int, default=12)
            sub.add_argument("--hash-mb", type=int, default=256)
            sub.add_argument("--pilot-positions", type=int, default=50)
            sub.add_argument("--seed", type=int, default=42)
    predict_parser.add_argument("--format", choices=("text", "json"), default="text")
    return parser


def _print_workflow_status() -> None:
    print("Implemented:")
    print("  validate-config  validate typed TOML and structural invariants")
    print("  init-results     create canonical generated-output directories")
    print("  extract-features create or reload a validated feature checkpoint")
    print("  train            fit, calibrate, evaluate, and save one baseline model")
    print("  benchmark-baselines compare fixed CPU model families on one checkpoint and split")
    print("  benchmark-classification-strategies compare LightGBM multiclass and one-vs-rest")
    print("  train --automl flaml tune LightGBM regression and multiclass classification")
    print("  benchmark-tuning-methods compare corrected FLAML CFO and random search")
    print("  extract-maia-features create or resume a frozen Maia feature extension")
    print("  benchmark-maia compare saved LightGBM parameters with cached Maia/context features")
    print("  extract-maia-stockfish-features create/resume sealed Maia-weighted Stockfish band features")
    print("  explain-models   create global and local TreeSHAP reports for comparable LightGBM runs")
    print("  predict-fen       score a supplied position with a saved model")
    print("  search-fens       rank checkpoint positions by move-error probability")


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "workflow-status":
        _print_workflow_status()
        return 0

    try:
        # Single-position inference uses only the selected run's saved configuration.
        config = None if args.command == "predict-fen" else load_config(Path(args.config))
        if args.command in {"extract-maia-features", "benchmark-maia"}:
            from chess_complexity.maia.experiment import supervised
            options = {"config": config, "checkpoint": args.checkpoint,
                       "extension": args.feature_extension}
            mode = "extract" if args.command == "extract-maia-features" else "benchmark"
            if mode == "extract":
                options.update(baseline=args.baseline_run, outer_split=args.outer_split_game_ids,
                               weights=args.maia_weights, pilot=not args.full, batch_size=args.batch_size)
            else:
                options.update(output=args.output, bootstrap_repeats=args.bootstrap_repeats)
            import json

            from chess_complexity.run_jobs import run_lock
            with run_lock(config.paths.logs_dir / "supervised_run.lock"):
                complete = supervised(mode, options, args.time_budget_minutes,
                                      progress=lambda event: print(json.dumps(event), flush=True))
            return 0 if complete else 1
        if args.command == "extract-maia-stockfish-features":
            from chess_complexity.maia.stockfish import extract
            import json
            from chess_complexity.run_jobs import run_lock
            bands = [band.__dict__ for band in config.targets.bands]
            with run_lock(config.paths.logs_dir / "supervised_run.lock"):
                output = extract(args.maia_extension, args.feature_extension, args.engine, bands,
                                 nodes=args.nodes, workers=args.workers, hash_mb=args.hash_mb,
                                 policy_mass=args.policy_mass,
                                 pilot_positions=args.pilot_positions, seed=args.seed,
                                 deadline=time.monotonic() + args.time_budget_minutes * 60,
                                 progress=lambda event: print(json.dumps(event), flush=True))
            print(f"Stockfish feature extension: {output}")
            return 0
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
            if args.automl is not None:
                if args.feature_extension is not None:
                    raise ConfigError("FLAML training does not support --feature-extension.")
                if args.model is not None or args.classification_strategy is not None or args.split_game_ids is not None:
                    raise ConfigError("FLAML tuning cannot be combined with fixed-model train overrides.")
                if args.time_budget_minutes is None or args.outer_split_game_ids is None or args.inner_split_game_ids is None:
                    raise ConfigError("FLAML tuning requires --time-budget-minutes, --outer-split-game-ids, and --inner-split-game-ids.")
                directory, complete = tune_lightgbm(
                    args.checkpoint, config, outer_split_file=args.outer_split_game_ids,
                    inner_split_file=args.inner_split_game_ids, time_budget_minutes=args.time_budget_minutes,
                )
                print(f"LightGBM tuning comparison: {directory}")
                return 0 if complete else 1
            if args.time_budget_minutes is not None or args.outer_split_game_ids is not None or args.inner_split_game_ids is not None:
                raise ConfigError("Tuning-only train options require --automl flaml.")
            directory = train_checkpoint(
                args.checkpoint, config, split_file=args.split_game_ids, model_family=args.model,
                classification_strategy=args.classification_strategy,
                feature_extension=args.feature_extension,
            )
            print(f"Completed model run: {directory}")
            return 0
        if args.command == "benchmark-tuning-methods":
            directory, complete = benchmark_tuning_methods(
                args.checkpoint, config, outer_split_file=args.outer_split_game_ids,
                inner_split_file=args.inner_split_game_ids, tuning_folds_file=args.tuning_fold_game_ids,
                time_budget_minutes=args.time_budget_minutes,
            )
            print(f"CFO versus random tuning comparison: {directory}")
            return 0 if complete else 1
        if args.command == "benchmark-baselines":
            directory, complete = benchmark_baselines(
                args.checkpoint, config, split_file=args.split_game_ids,
                families=tuple(args.models), time_budget_minutes=args.time_budget_minutes,
            )
            print(f"Baseline comparison: {directory}")
            return 0 if complete else 1
        if args.command == "benchmark-classification-strategies":
            directory, complete = benchmark_classification_strategies(
                args.checkpoint, config, outer_split_file=args.outer_split_game_ids,
                time_budget_minutes=args.time_budget_minutes,
                preparation_budget_minutes=args.preparation_budget_minutes,
            )
            print(f"Classification strategy comparison: {directory}")
            return 0 if complete else 1
        if args.command == "explain-models":
            directory = explain_models(
                tuple(args.model_runs), args.checkpoint, config, sample_size=args.sample_size,
                sample_seed=args.sample_seed, time_budget_minutes=args.time_budget_minutes,
                worker_threads=args.worker_threads, feature_extension=args.feature_extension,
            )
            print(f"SHAP explanation report: {directory}")
            return 0
        if args.command == "predict-fen":
            result = predict_fen(
                args.model_run, args.fen, checkpoint_override=args.checkpoint,
                clock_seconds=args.clock_seconds, time_control=args.time_control,
                mover_rating=args.mover_rating, opponent_rating=args.opponent_rating,
                preceding_fens=args.preceding_fens, allow_history_padding=args.allow_history_padding,
                maia_weights=args.maia_weights, scored_row=args.scored_row,
            )
            if args.format == "json":
                import json
                print(json.dumps(result, indent=2))
            else:
                print(f"Model run: {result['model_run']}")
                print(f"Checkpoint: {result['checkpoint']}")
                print(f"Predicted log-CPL: {result['predicted_log_cpl']:.4f}")
                print(f"Probabilities: {result['probability_semantics']}")
                for band in result["bands"]:
                    lower = band.get("minimum")
                    upper = band.get("maximum")
                    cpl_range = (f"< {upper}" if lower is None else
                                 f">= {lower}" if upper is None else f"[{lower}, {upper})")
                    print(f"{band['name']}: {band['probability']:.3%} "
                          f"(CPL pawns {cpl_range}; "
                          f"threshold {band['decision_threshold']:.0%}; flagged={band['flagged']})")
                print(f"Elapsed: {result['elapsed_ms']:.1f} ms")
                if result.get("history", {}).get("missing_ply_offsets"):
                    print(f"Unavailable history at ply offsets: {result['history']['missing_ply_offsets']}")
                if result.get("maia_context"):
                    context = result["maia_context"]
                    print(f"Maia history: {context['preceding_positions_supplied']} preceding positions, "
                          f"{context['padded_positions']} padded.")
                    if context["missing_clock_features"]:
                        print("Missing clock features: " + ", ".join(context["missing_clock_features"]))
                print(f"Warning: {result['warning']}")
            return 0
        if args.command == "search-fens":
            directory, summary = search_checkpoint(
                args.model_run, args.checkpoint, split=args.split, top_n=args.top_n,
                max_games=args.max_games, output_root=config.paths.fen_search_dir,
                extension_override=args.feature_extension,
            )
            print(f"FEN search output: {directory}")
            print(f"Searched {summary['searched_positions']} positions from {summary['searched_games']} games.")
            print(f"Evaluation partition: {summary['evaluation_partition']}")
            return 0
    except (ConfigError, CheckpointCompatibilityError, TrainingContractError, OSError, ValueError) as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    raise AssertionError(f"Unhandled command: {args.command}")

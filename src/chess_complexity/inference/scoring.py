"""Saved-model inference for individual FENs and feature checkpoints."""

from __future__ import annotations

import json
import math
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import chess
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from chess_complexity.checkpoints import (
    METADATA_NAME,
    PREDICTOR_COLUMNS_NAME,
    extractor_identity,
    sha256_file,
)
from chess_complexity.features.clock import inference_clock_feature_values
from chess_complexity.features.fen import extract_fen_features
from chess_complexity.features.parsers import parse_time_control_components
from chess_complexity.modeling.training import TrainingContractError, load_model_run


def _read_json(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TrainingContractError(f"Cannot read {label}: {path}") from exc
    if not isinstance(value, dict):
        raise TrainingContractError(f"Invalid {label}: expected an object.")
    return value


def resolve_checkpoint(model_run: Path, checkpoint_override: Path | None = None) -> tuple[Path, dict[str, Any]]:
    """Resolve a run's immutable checkpoint without reading its source CSV."""

    model_run = model_run.resolve()
    training = _read_json(model_run / "training_config.json", "training configuration")
    recorded = training.get("checkpoint", {})
    if not isinstance(recorded, dict):
        raise TrainingContractError("Model run has no checkpoint identity.")
    recorded_path = recorded.get("path")
    if checkpoint_override is None and (not isinstance(recorded_path, str) or not recorded_path.strip()):
        raise TrainingContractError("Model run has no usable checkpoint path; provide --checkpoint.")
    checkpoint = (checkpoint_override or Path(recorded_path)).resolve()
    metadata = _read_json(checkpoint / METADATA_NAME, "checkpoint metadata")
    checkpoint_file = metadata.get("checkpoint_file")
    if not isinstance(checkpoint_file, str) or Path(checkpoint_file).name != checkpoint_file:
        raise TrainingContractError("Checkpoint metadata has an invalid checkpoint file name.")
    artifact = checkpoint / checkpoint_file
    if not artifact.is_file() or sha256_file(artifact) != metadata.get("checkpoint_sha256"):
        raise TrainingContractError("Checkpoint artifact is missing or corrupt.")
    if metadata.get("checkpoint_sha256") != recorded.get("sha256"):
        raise TrainingContractError("Checkpoint identity does not match the model run.")
    if metadata.get("extraction_fingerprint") != recorded.get("extraction_fingerprint"):
        raise TrainingContractError("Checkpoint extraction settings do not match the model run.")
    extraction = metadata.get("extraction", {})
    if not isinstance(extraction, dict) or extraction.get("extractor") != extractor_identity():
        raise TrainingContractError("Checkpoint extractor is incompatible with the installed feature code.")
    return checkpoint, metadata


def _feature_columns(checkpoint: Path) -> list[str]:
    manifest = pd.read_csv(checkpoint / PREDICTOR_COLUMNS_NAME)
    if list(manifest.columns) != ["column"]:
        raise TrainingContractError("Checkpoint feature manifest schema is invalid.")
    columns = manifest["column"].astype(str).tolist()
    if not columns or len(columns) != len(set(columns)):
        raise TrainingContractError("Checkpoint feature manifest is invalid.")
    return columns


def _score_loaded(models: tuple[Any, Any, Any, list[str], list[str]], features: pd.DataFrame, threads: int) -> tuple[np.ndarray, np.ndarray]:
    regression, _, calibrated, columns, classes = models
    if features.columns.tolist() != columns:
        raise TrainingContractError("Prediction features must match saved training order exactly.")
    values = features.apply(pd.to_numeric, errors="coerce")
    if (values.isna() & features.notna()).any().any() or np.isinf(values.to_numpy(dtype=float)).any():
        raise TrainingContractError("Prediction features contain invalid numeric values.")
    with threadpool_limits(limits=threads):
        predicted = np.asarray(regression.predict(values))
        probabilities = np.asarray(calibrated.predict_proba(values))
    if predicted.shape != (len(values),) or probabilities.shape != (len(values), len(classes)):
        raise TrainingContractError("Model produced an invalid prediction shape.")
    if not np.isfinite(predicted).all() or not np.isfinite(probabilities).all():
        raise TrainingContractError("Model produced nonfinite predictions.")
    if (probabilities < 0).any() or (probabilities > 1).any() or not np.allclose(probabilities.sum(axis=1), 1.0):
        raise TrainingContractError("Model probabilities must be bounded and sum to one.")
    return predicted, probabilities


def _fen_feature_row(fen: str, metadata: dict[str, Any], columns: list[str], *, clock_seconds: float | None, time_control: str | None) -> pd.DataFrame:
    try:
        board = chess.Board(fen)
    except ValueError as exc:
        raise TrainingContractError(f"Invalid FEN: {exc}") from exc
    if not board.is_valid():
        raise TrainingContractError("FEN describes an invalid chess position.")
    if not any(board.legal_moves):
        raise TrainingContractError("FEN is terminal and has no legal move to score.")
    extraction = metadata["extraction"]
    if extraction.get("use_eval_stats"):
        raise TrainingContractError("Single-FEN scoring does not support models requiring engine features.")
    record: dict[str, float] = {}
    if extraction.get("use_fen"):
        enabled = {name: True for name in extraction.get("fen_feature_groups", [])}
        record.update(extract_fen_features(fen, enabled))
    if extraction.get("use_clock"):
        if clock_seconds is None or not math.isfinite(clock_seconds) or clock_seconds < 0:
            raise TrainingContractError("Clock-enabled models require finite --clock-seconds >= 0.")
        base, increment = parse_time_control_components(time_control)
        if not np.isfinite(base) or not np.isfinite(increment) or base <= 0 or increment < 0:
            raise TrainingContractError("Clock-enabled models require a valid positive-base --time-control such as 180+2.")
        record.update(inference_clock_feature_values(clock_seconds, str(time_control)))
    missing = [column for column in columns if column not in record]
    if missing:
        raise TrainingContractError(f"Cannot construct required inference features: {', '.join(missing[:5])}")
    return pd.DataFrame([[record[column] for column in columns]], columns=columns)


def predict_fen(model_run: Path, fen: str, *, checkpoint_override: Path | None = None,
                clock_seconds: float | None = None, time_control: str | None = None) -> dict[str, Any]:
    """Score one new position using its run's exact feature contract."""

    started = time.perf_counter()
    checkpoint, metadata = resolve_checkpoint(model_run, checkpoint_override)
    models = load_model_run(model_run)
    columns = _feature_columns(checkpoint)
    if columns != models[3]:
        raise TrainingContractError("Checkpoint and model run feature order disagree.")
    row = _fen_feature_row(fen, metadata, columns, clock_seconds=clock_seconds, time_control=time_control)
    training = _read_json(model_run.resolve() / "training_config.json", "training configuration")
    predicted, probabilities = _score_loaded(models, row, int(training.get("runtime", {}).get("worker_threads", 8)))
    bands = training["target"]["bands"]
    result_bands = []
    for index, band in enumerate(bands):
        probability = float(probabilities[0, index])
        result_bands.append({
            "name": band["name"], "probability": probability,
            "decision_threshold": band["decision_threshold"],
            "flagged": probability >= band["decision_threshold"],
        })
    return {
        "fen": fen, "predicted_log_cpl": float(predicted[0]), "bands": result_bands,
        "model_run": str(model_run.resolve()), "checkpoint": str(checkpoint),
        "feature_count": len(columns), "elapsed_ms": (time.perf_counter() - started) * 1000,
        "warning": "Probabilities are estimates for this position and do not establish generalization beyond the training population.",
    }


def _split_games(model_run: Path, split: str) -> set[int]:
    split_file = model_run / "split_game_ids.csv"
    assignment = pd.read_csv(split_file)
    required = {"game_id", "preassigned_data_split"}
    if not required.issubset(assignment.columns):
        raise TrainingContractError("Model split file has an invalid schema.")
    if assignment.duplicated("game_id").any() or not assignment["preassigned_data_split"].isin(["train", "calibration", "test"]).all():
        raise TrainingContractError("Model split file is invalid.")
    selected = assignment.loc[assignment["preassigned_data_split"] == split, "game_id"]
    if selected.empty:
        raise TrainingContractError(f"No games exist in the requested {split!r} split.")
    return set(pd.to_numeric(selected, errors="raise").astype(int))


def _timestamped_directory(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    return root / f"{datetime.now(UTC).strftime('%Y%m%d_%H%M%SZ')}_{uuid.uuid4().hex[:8]}__fen_search"


def search_checkpoint(model_run: Path, checkpoint: Path, *, split: str, top_n: int, max_games: int,
                      output_root: Path) -> tuple[Path, dict[str, Any]]:
    """Score a bounded, saved game split without reading the source CSV."""

    if split not in {"train", "calibration", "test"}:
        raise TrainingContractError("--split must be train, calibration, or test.")
    if top_n <= 0 or max_games <= 0:
        raise TrainingContractError("--top-n and --max-games must be positive.")
    started = time.perf_counter()
    resolved, metadata = resolve_checkpoint(model_run, checkpoint)
    columns = _feature_columns(resolved)
    models = load_model_run(model_run)
    if columns != models[3]:
        raise TrainingContractError("Checkpoint and model run feature order disagree.")
    artifact = resolved / str(metadata["checkpoint_file"])
    frame = pd.read_pickle(artifact)
    if "game_id" not in frame or "ply_number" not in frame or "pre_fen" not in frame:
        raise TrainingContractError("Checkpoint lacks required position identity columns.")
    if any(column not in frame for column in columns):
        raise TrainingContractError("Checkpoint lacks saved predictor columns.")
    eligible_games = _split_games(model_run.resolve(), split)
    selected_games = sorted(set(pd.to_numeric(frame["game_id"], errors="raise").astype(int)).intersection(eligible_games))[:max_games]
    selected = frame.loc[frame["game_id"].isin(selected_games)].copy()
    if selected.empty:
        raise TrainingContractError("No checkpoint positions remain in the requested saved split.")
    training = _read_json(model_run.resolve() / "training_config.json", "training configuration")
    predicted, probabilities = _score_loaded(models, selected[columns], int(training.get("runtime", {}).get("worker_threads", 8)))
    classes = models[4]
    for index, name in enumerate(classes):
        selected[f"p_{name}"] = probabilities[:, index]
    selected["predicted_log_cpl"] = predicted
    thresholds = {band["name"]: band["decision_threshold"] for band in training["target"]["bands"]}
    for name in classes:
        selected[f"flag_{name}"] = selected[f"p_{name}"] >= thresholds[name]
    errors = [name for name in classes if name != "accurate"]
    selected["max_error_probability"] = selected[[f"p_{name}" for name in errors]].max(axis=1)
    selected["max_error_category"] = selected[[f"p_{name}" for name in errors]].idxmax(axis=1).str.removeprefix("p_")
    selected["model_split"] = split
    base_columns = [column for column in ("game_id", "source_game_id", "ply_number", "full_move", "Player", "MoveUCI", "TimeControl", "WhiteElo", "BlackElo", "pre_fen") if column in selected]
    probability_columns = [f"p_{name}" for name in classes] + [f"flag_{name}" for name in classes]
    output_columns = base_columns + ["model_split", "predicted_log_cpl", "max_error_category", "max_error_probability"] + probability_columns
    overall = selected.sort_values(["max_error_probability", "game_id", "ply_number"], ascending=[False, True, True], kind="stable").head(top_n)[output_columns]
    by_band = []
    for name in errors:
        part = selected.sort_values([f"p_{name}", "game_id", "ply_number"], ascending=[False, True, True], kind="stable").head(top_n).copy()
        part["ranked_category"] = name
        part["ranked_probability"] = part[f"p_{name}"]
        part["category_rank"] = np.arange(1, len(part) + 1)
        by_band.append(part)
    per_band = pd.concat(by_band, ignore_index=True)[output_columns + ["ranked_category", "ranked_probability", "category_rank"]]
    destination = _timestamped_directory(output_root)
    temporary = destination.with_name(f".{destination.name}.tmp")
    temporary.mkdir()
    try:
        overall.to_csv(temporary / "top_high_risk_fens.csv", index=False)
        per_band.to_csv(temporary / "top_high_risk_fens_by_band.csv", index=False)
        summary = {
            "status": "complete", "model_run": str(model_run.resolve()), "checkpoint": str(resolved),
            "checkpoint_sha256": metadata["checkpoint_sha256"], "split": split,
            "evaluation_partition": training.get("evaluation_partition", "outer_test"),
            "eligible_games": len(eligible_games), "searched_games": len(selected_games),
            "searched_positions": len(selected), "top_n": top_n, "max_games": max_games,
            "ranking": "max probability across inaccuracy, mistake, blunder, and severe_blunder; severity is not weighted",
            "elapsed_seconds": time.perf_counter() - started,
        }
        (temporary / "search_config.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        (temporary / "completion.json").write_text(json.dumps({"status": "complete"}, indent=2), encoding="utf-8")
        temporary.replace(destination)
    except Exception:
        import shutil
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return destination, summary

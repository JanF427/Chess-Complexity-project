"""Saved-model inference for individual FENs and feature checkpoints."""

from __future__ import annotations

import json
import math
import pickle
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
    CHECKPOINT_VERSION,
    MANIFEST_NAME,
    METADATA_NAME,
    PREDICTOR_COLUMNS_NAME,
    extractor_identity,
    fingerprint,
    sha256_file,
)
from chess_complexity.features.clock import inference_clock_feature_values
from chess_complexity.features.fen import extract_fen_features
from chess_complexity.features.parsers import parse_time_control_components
from chess_complexity.modeling.training import (
    TrainingContractError,
    _check_predictions,
    _numeric_features,
    load_model_run,
)

BATCH_ROWS = 1024


def _load_run(model_run: Path) -> tuple[tuple, dict[str, Any]]:
    try:
        models = load_model_run(model_run)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, EOFError, pickle.UnpicklingError) as exc:
        raise TrainingContractError(f"Cannot load saved model run: {exc}") from exc
    training = _read_json(model_run.resolve() / "training_config.json", "training configuration")
    runtime = training.get("runtime")
    if not isinstance(runtime, dict):
        raise TrainingContractError("Saved runtime settings are invalid.")
    threads = runtime.get("worker_threads")
    if isinstance(threads, bool) or not isinstance(threads, int) or threads <= 0:
        raise TrainingContractError("Saved worker_threads must be a positive integer.")
    if not isinstance(training.get("probability_semantics"), str):
        raise TrainingContractError("Saved probability semantics are missing.")
    for band in training["target"]["bands"]:
        threshold = band.get("decision_threshold")
        if not isinstance(threshold, (int, float)) or not 0 <= threshold <= 1:
            raise TrainingContractError("Saved decision threshold must be between zero and one.")
    return models, training


def _provenance(model_run: Path, checkpoint: Path, metadata: dict[str, Any],
                training: dict[str, Any], columns: list[str]) -> dict[str, Any]:
    return {
        "model_run": str(model_run.resolve()), "checkpoint": str(checkpoint),
        "model_manifest_sha256": sha256_file(model_run / "artifact_manifest.json"),
        "checkpoint_sha256": metadata["checkpoint_sha256"],
        "extraction_fingerprint": metadata["extraction_fingerprint"],
        "feature_order_sha256": fingerprint({"columns": columns}),
        "feature_columns": columns, "feature_count": len(columns),
        "source": metadata.get("source"), "class_order": training["class_order"],
        "target": training["target"], "runtime": training["runtime"],
        "probability_semantics": training["probability_semantics"],
        "evaluation_partition": training.get("evaluation_partition", "unspecified"),
    }


def _read_json(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TrainingContractError(f"Cannot read {label}: {path}") from exc
    if not isinstance(value, dict):
        raise TrainingContractError(f"Invalid {label}: expected an object.")
    return value


def _read_csv(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path)
    except (OSError, ValueError) as exc:
        raise TrainingContractError(f"Cannot read CSV artifact: {path}") from exc


def resolve_checkpoint(model_run: Path, checkpoint_override: Path | None = None, *,
                       verify_artifact: bool = False, verify_extractor: bool = True) -> tuple[Path, dict[str, Any]]:
    """Resolve a run's immutable checkpoint without reading its source CSV."""

    model_run = model_run.resolve()
    training = _read_json(model_run / "training_config.json", "training configuration")
    recorded = training.get("checkpoint", {})
    if not isinstance(recorded, dict) or not all(
        isinstance(recorded.get(key), str) and len(recorded[key]) == 64
        for key in ("sha256", "extraction_fingerprint")
    ):
        raise TrainingContractError("Model run has no checkpoint identity.")
    recorded_path = recorded.get("path")
    if checkpoint_override is None and (not isinstance(recorded_path, str) or not recorded_path.strip()):
        raise TrainingContractError("Model run has no usable checkpoint path; provide --checkpoint.")
    checkpoint = (checkpoint_override or Path(recorded_path)).resolve()
    metadata = _read_json(checkpoint / METADATA_NAME, "checkpoint metadata")
    checkpoint_file = metadata.get("checkpoint_file")
    if (not isinstance(checkpoint_file, str) or not checkpoint_file
            or checkpoint_file in {".", ".."} or "/" in checkpoint_file
            or "\\" in checkpoint_file or ":" in checkpoint_file):
        raise TrainingContractError("Checkpoint metadata has an invalid checkpoint file name.")
    artifact = checkpoint / checkpoint_file
    if verify_artifact and (not artifact.is_file() or sha256_file(artifact) != metadata.get("checkpoint_sha256")):
        raise TrainingContractError("Checkpoint artifact is missing or corrupt.")
    if metadata.get("checkpoint_sha256") != recorded.get("sha256"):
        raise TrainingContractError("Checkpoint identity does not match the model run.")
    if metadata.get("extraction_fingerprint") != recorded.get("extraction_fingerprint"):
        raise TrainingContractError("Checkpoint extraction settings do not match the model run.")
    extraction = metadata.get("extraction", {})
    if (metadata.get("checkpoint_version") != CHECKPOINT_VERSION
            or not isinstance(extraction, dict)
            or fingerprint(extraction) != recorded["extraction_fingerprint"]):
        raise TrainingContractError("Checkpoint extraction fingerprint is invalid.")
    if verify_extractor and extraction.get("extractor") != extractor_identity():
        raise TrainingContractError("Checkpoint extractor is incompatible with the installed feature code.")
    return checkpoint, metadata


def _feature_columns(checkpoint: Path, metadata: dict[str, Any]) -> list[str]:
    manifest = _read_csv(checkpoint / PREDICTOR_COLUMNS_NAME)
    if list(manifest.columns) != ["column"]:
        raise TrainingContractError("Checkpoint feature manifest schema is invalid.")
    columns = manifest["column"].tolist()
    if (not columns or any(not isinstance(name, str) or not name.strip() for name in columns)
            or len(columns) != len(set(columns))):
        raise TrainingContractError("Checkpoint feature manifest is invalid.")
    groups = _read_json(checkpoint / MANIFEST_NAME, "feature groups")
    if any(not isinstance(groups.get(group), list) for group in ("fen", "clock", "eval")):
        raise TrainingContractError("Checkpoint feature groups are invalid.")
    if columns != metadata.get("predictor_columns") or columns != groups["fen"] + groups["clock"] + groups["eval"]:
        raise TrainingContractError("Checkpoint feature manifests disagree.")
    return columns


def _score_loaded(models: tuple[Any, Any, Any, list[str], list[str]], features: pd.DataFrame, threads: int,
                  correction: dict[str, Any] | None = None) -> tuple[np.ndarray, np.ndarray]:
    regression, raw, calibrated, columns, classes = models
    if features.columns.tolist() != columns:
        raise TrainingContractError("Prediction features must match saved training order exactly.")
    values = _numeric_features(features)
    with threadpool_limits(limits=threads):
        predicted = np.asarray(regression.predict(values))
        corrected = (correction or {}).get("recommended_probability_type") == "raw_prior_adjusted"
        probabilities = np.asarray((raw if corrected else calibrated).predict_proba(values))
        if corrected:
            probabilities = _prior_adjusted(probabilities, correction, classes)
    _check_predictions(predicted, probabilities, len(values), len(classes))
    return predicted, probabilities


def _score_with_metadata(models, features, training):
    correction = training.get("prior_correction") or {}
    if correction.get("recommended_probability_type") == "raw_prior_adjusted":
        return _score_loaded(models, features, training["runtime"]["worker_threads"], correction)
    return _score_loaded(models, features, training["runtime"]["worker_threads"])


def _prior_adjusted(probabilities: np.ndarray, correction: dict[str, Any], classes: list[str]) -> np.ndarray:
    """Apply a saved balanced-to-natural prior adjustment to model probabilities."""
    try:
        train = np.asarray([correction["training_prior"][name] for name in classes], dtype=float)
        natural = np.asarray([correction["calibration_prior"][name] for name in classes], dtype=float)
    except (KeyError, TypeError, ValueError) as exc:
        raise TrainingContractError("Saved prior-correction metadata is invalid.") from exc
    if (train <= 0).any() or (natural <= 0).any():
        raise TrainingContractError("Saved prior-correction metadata contains a zero prior.")
    adjusted = probabilities * (natural / train)[None, :]
    adjusted /= adjusted.sum(axis=1, keepdims=True)
    if not np.isfinite(adjusted).all() or not np.allclose(adjusted.sum(axis=1), 1.0):
        raise TrainingContractError("Prior-adjusted probabilities are invalid.")
    return adjusted


def _fen_feature_row(fen: str, metadata: dict[str, Any], columns: list[str], *, clock_seconds: float | None, time_control: str | None) -> pd.DataFrame:
    try:
        board = chess.Board(fen)
    except ValueError as exc:
        raise TrainingContractError(f"Invalid FEN: {exc}") from exc
    if not board.is_valid():
        raise TrainingContractError("FEN describes an invalid chess position.")
    if board.is_game_over():
        raise TrainingContractError("FEN is terminal; there is no ongoing game to score.")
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
                clock_seconds: float | None = None, time_control: str | None = None,
                mover_rating: float | None = None, opponent_rating: float | None = None,
                preceding_fens: list[str] | None = None, allow_history_padding: bool = False,
                maia_weights: Path | None = None) -> dict[str, Any]:
    """Score one new position using its run's exact feature contract."""

    started = time.perf_counter()
    models, training = _load_run(model_run)
    checkpoint, metadata = resolve_checkpoint(model_run, checkpoint_override)
    columns = _feature_columns(checkpoint, metadata)
    from chess_complexity.maia.inference import extension_contract, feature_row
    extension = extension_contract(training, columns, models[3])
    if extension is None and columns != models[3]:
        raise TrainingContractError("Checkpoint and model run feature order disagree.")
    row = _fen_feature_row(fen, metadata, columns, clock_seconds=clock_seconds, time_control=time_control)
    context = None
    if extension:
        extra, context = feature_row(extension, fen, mover_rating=mover_rating,
            opponent_rating=opponent_rating, preceding_fens=preceding_fens,
            allow_history_padding=allow_history_padding, clock_seconds=clock_seconds,
            time_control=time_control, weights=maia_weights)
        row = pd.concat([row, extra], axis=1)
        columns = models[3]
    predicted, probabilities = _score_with_metadata(models, row, training)
    probability_type = "calibrated"
    correction = training.get("prior_correction")
    if isinstance(correction, dict) and correction.get("recommended_probability_type") == "raw_prior_adjusted":
        probability_type = "raw_prior_adjusted"
    bands = training["target"]["bands"]
    result_bands = []
    for index, band in enumerate(bands):
        probability = float(probabilities[0, index])
        result_bands.append({
            **band, "probability": probability,
            "flagged": probability >= band["decision_threshold"],
        })
    return {
        **_provenance(model_run, checkpoint, metadata, training, columns),
        "fen": fen, "predicted_log_cpl": float(predicted[0]), "bands": result_bands,
        "probability_type": probability_type,
        "maia_context": context,
        "clock_seconds": clock_seconds if extension or metadata["extraction"].get("use_clock") else None,
        "time_control": time_control if extension or metadata["extraction"].get("use_clock") else None,
        "elapsed_ms": (time.perf_counter() - started) * 1000,
        "warning": "Probabilities are estimates for this position and do not establish generalization beyond the training population.",
    }


def _integer_ids(values: pd.Series, label: str) -> pd.Series:
    try:
        numeric = pd.to_numeric(values, errors="raise")
        if (numeric.isna().any() or not np.isfinite(numeric).all()
                or (numeric % 1 != 0).any() or (numeric < 0).any()):
            raise ValueError("not nonnegative integers")
        return numeric.astype("int64")
    except (ValueError, TypeError, OverflowError) as exc:
        raise TrainingContractError(f"Invalid {label}: expected nonnegative integer IDs.") from exc


def _split_games(model_run: Path, split: str) -> set[int]:
    split_file = model_run / "split_game_ids.csv"
    manifest = _read_json(model_run / "artifact_manifest.json", "model manifest")
    if "split_game_ids.csv" not in manifest or sha256_file(split_file) != manifest["split_game_ids.csv"]:
        raise TrainingContractError("Model split file is missing from its manifest or corrupt.")
    assignment = _read_csv(split_file)
    required = {"game_id", "preassigned_data_split"}
    if not required.issubset(assignment.columns):
        raise TrainingContractError("Model split file has an invalid schema.")
    assignment["game_id"] = _integer_ids(assignment["game_id"], "split game IDs")
    if assignment.duplicated("game_id").any() or not assignment["preassigned_data_split"].isin(["train", "calibration", "test"]).all():
        raise TrainingContractError("Model split file is invalid.")
    training = _read_json(model_run / "training_config.json", "training configuration")
    identity = fingerprint({"games": assignment[["game_id", "preassigned_data_split"]]
                            .sort_values("game_id").to_dict("records")})
    identities = training.get("identities")
    if not isinstance(identities, dict) or identity != identities.get("split"):
        raise TrainingContractError("Model split assignment disagrees with its saved identity.")
    selected = assignment.loc[assignment["preassigned_data_split"] == split, "game_id"]
    if selected.empty:
        raise TrainingContractError(f"No games exist in the requested {split!r} split.")
    return set(selected)


def _timestamped_directory(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    return root / f"{datetime.now(UTC).strftime('%Y%m%d_%H%M%SZ')}_{uuid.uuid4().hex[:8]}__fen_search"


def search_checkpoint(model_run: Path, checkpoint: Path, *, split: str, top_n: int, max_games: int,
                      output_root: Path, extension_override: Path | None = None) -> tuple[Path, dict[str, Any]]:
    """Score a bounded, saved game split without reading the source CSV."""

    if split not in {"train", "calibration", "test"}:
        raise TrainingContractError("--split must be train, calibration, or test.")
    if any(isinstance(value, bool) or not isinstance(value, int) or value <= 0
           for value in (top_n, max_games)):
        raise TrainingContractError("--top-n and --max-games must be positive.")
    started = time.perf_counter()
    models, training = _load_run(model_run)
    eligible_games = _split_games(model_run.resolve(), split)
    resolved, metadata = resolve_checkpoint(model_run, checkpoint, verify_artifact=True,
                                             verify_extractor=False)
    columns = _feature_columns(resolved, metadata)
    from chess_complexity.maia.inference import cached_rows, extension_contract
    extension = extension_contract(training, columns, models[3])
    if extension is None and columns != models[3]:
        raise TrainingContractError("Checkpoint and model run feature order disagree.")
    artifact = resolved / str(metadata["checkpoint_file"])
    try:
        frame = pd.read_pickle(artifact)
    except (OSError, ValueError, EOFError, pickle.UnpicklingError) as exc:
        raise TrainingContractError("Cannot read checkpoint feature table.") from exc
    if not isinstance(frame, pd.DataFrame) or frame.columns.tolist() != metadata.get("frame_columns"):
        raise TrainingContractError("Checkpoint table disagrees with its column manifest.")
    if any(name not in frame for name in ("game_id", "source_game_id", "ply_number", "pre_fen")):
        raise TrainingContractError("Checkpoint lacks required position identity columns.")
    if any(column not in frame for column in columns):
        raise TrainingContractError("Checkpoint lacks saved predictor columns.")
    frame["game_id"] = _integer_ids(frame["game_id"], "checkpoint game IDs")
    frame["ply_number"] = _integer_ids(frame["ply_number"], "checkpoint ply IDs")
    if (frame.duplicated(["game_id", "ply_number"]).any()
            or frame["source_game_id"].isna().any()
            or frame["source_game_id"].astype(str).str.strip().eq("").any()
            or (frame.groupby("source_game_id")["game_id"].nunique() > 1).any()
            or (frame.groupby("game_id")["source_game_id"].nunique() > 1).any()):
        raise TrainingContractError("Checkpoint contains duplicate position keys or aliased game IDs.")
    if not eligible_games.issubset(set(frame["game_id"])):
        raise TrainingContractError("Checkpoint does not contain every game in the requested split.")
    eligible_positions = int(frame["game_id"].isin(eligible_games).sum())
    selected_games = sorted(eligible_games)[:max_games]
    selected = frame.loc[frame["game_id"].isin(selected_games)].copy().reset_index(drop=True)
    del frame
    if extension:
        selected = cached_rows(extension, selected, metadata, extension_override)
        columns = models[3]
    if selected.empty:
        raise TrainingContractError("No checkpoint positions remain in the requested saved split.")
    predicted = np.empty(len(selected))
    probabilities = np.empty((len(selected), len(models[4])))
    for start in range(0, len(selected), BATCH_ROWS):
        end = min(start + BATCH_ROWS, len(selected))
        predicted[start:end], probabilities[start:end] = _score_with_metadata(
            models, selected.iloc[start:end][columns], training,
        )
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
            **_provenance(model_run, resolved, metadata, training, columns),
            "status": "complete", "split": split,
            "probability_type": (training.get("prior_correction") or {}).get("recommended_probability_type", "calibrated"),
            "split_sha256": sha256_file(model_run / "split_game_ids.csv"),
            "selected_game_ids": selected_games, "eligible_positions": eligible_positions,
            "batch_rows": BATCH_ROWS,
            "eligible_games": len(eligible_games), "searched_games": len(selected_games),
            "searched_positions": len(selected), "top_n": top_n, "max_games": max_games,
            "ranking": "max probability across inaccuracy, mistake, blunder, and severe_blunder; severity is not weighted",
            "elapsed_seconds": time.perf_counter() - started,
        }
        (temporary / "search_config.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        (temporary / "completion.json").write_text(json.dumps({"status": "complete"}, indent=2), encoding="utf-8")
        temporary.replace(destination)
    except Exception as exc:
        # Preserve failed output evidence rather than deleting a partially written report.
        (temporary / "completion.json").write_text(
            json.dumps({"status": "failed", "error": str(exc)}, indent=2), encoding="utf-8",
        )
        raise
    return destination, summary

"""Leakage-safe HistGradientBoosting training and persisted run contracts."""

from __future__ import annotations

import ctypes
import json
import multiprocessing
import platform
import queue
import shutil
import tempfile
import time
import warnings
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_fscore_support,
    r2_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from chess_complexity.checkpoints import (
    MANIFEST_NAME,
    METADATA_NAME,
    PREDICTOR_COLUMNS_NAME,
    CheckpointCompatibilityError,
    load_checkpoint,
    sha256_file,
)
from chess_complexity.config import ProjectConfig
from chess_complexity.progress import ProgressCallback

RUN_VERSION = 1
CLASS_COLUMN = "mistake_category"
LOG_TARGET_COLUMN = "log_cpl"
SPLIT_COLUMN = "preassigned_data_split"
SPLITS = ("train", "calibration", "test")
MODEL_FAMILIES = (
    "dummy", "linear", "hist-gradient-boosting", "extra-trees", "random-forest",
    "lightgbm", "catboost", "xgboost",
)


class TrainingContractError(ValueError):
    """Raised when a checkpoint, split, or saved model cannot be used safely."""


def _pipeline(estimator: Any, *, scale: bool = False) -> Pipeline:
    steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
    ]
    if scale:
        steps.append(("scaler", StandardScaler()))
    steps.append(("estimator", estimator))
    return Pipeline(steps)


def build_estimators(family: str, config: ProjectConfig) -> tuple[Any, Any, dict[str, Any]]:
    """Construct fixed CPU baseline estimators without hidden validation splits."""
    if family not in MODEL_FAMILIES:
        raise TrainingContractError(f"Unsupported baseline model family: {family}")
    seed, workers = config.random_seed, config.runtime.worker_threads
    if family == "dummy":
        return DummyRegressor(strategy="mean"), DummyClassifier(strategy="prior"), {"preset": "mean/prior"}
    if family == "linear":
        return (
            _pipeline(Ridge(alpha=1.0), scale=True),
            _pipeline(LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, random_state=seed), scale=True),
            {"preset": "ridge/logistic", "alpha": 1.0, "C": 1.0, "max_iter": 1000},
        )
    if family == "hist-gradient-boosting":
        common = {
            "learning_rate": config.model.hist_gradient_boosting_learning_rate,
            "max_iter": config.model.hist_gradient_boosting_max_iter,
            "max_leaf_nodes": config.model.hist_gradient_boosting_max_leaf_nodes,
            "min_samples_leaf": config.model.hist_gradient_boosting_min_samples_leaf,
            "early_stopping": False, "random_state": seed,
        }
        return HistGradientBoostingRegressor(**common), HistGradientBoostingClassifier(**common), common
    if family in {"extra-trees", "random-forest"}:
        regressor_type, classifier_type = (
            (ExtraTreesRegressor, ExtraTreesClassifier) if family == "extra-trees"
            else (RandomForestRegressor, RandomForestClassifier)
        )
        common = {"n_estimators": 100, "max_depth": 20, "min_samples_leaf": 2, "random_state": seed, "n_jobs": workers}
        return _pipeline(regressor_type(**common)), _pipeline(classifier_type(**common)), common
    if family == "lightgbm":
        try:
            from lightgbm import LGBMClassifier, LGBMRegressor
        except ImportError as exc:
            raise TrainingContractError("lightgbm is unavailable; install the cpu extra.") from exc
        common = {"n_estimators": 100, "learning_rate": 0.1, "num_leaves": 31, "random_state": seed, "n_jobs": workers, "verbosity": -1}
        return LGBMRegressor(objective="regression", **common), LGBMClassifier(objective="multiclass", **common), common
    if family == "catboost":
        try:
            from catboost import CatBoostClassifier, CatBoostRegressor
        except ImportError as exc:
            raise TrainingContractError("catboost is unavailable; install the cpu extra.") from exc
        common = {"iterations": 100, "learning_rate": 0.1, "depth": 6, "random_seed": seed, "thread_count": workers, "verbose": False, "allow_writing_files": False}
        return CatBoostRegressor(loss_function="RMSE", **common), CatBoostClassifier(loss_function="MultiClass", **common), common
    try:
        from xgboost import XGBClassifier, XGBRegressor
    except ImportError as exc:
        raise TrainingContractError("xgboost is unavailable.") from exc
    common = {"n_estimators": 100, "learning_rate": 0.1, "max_depth": 6, "random_state": seed, "n_jobs": workers, "tree_method": "hist"}
    return XGBRegressor(objective="reg:squarederror", **common), XGBClassifier(objective="multi:softprob", **common), common


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value)!r}")


def _write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, default=_json_default), encoding="utf-8")


def _resolved_parameters(estimator: Any) -> dict[str, Any]:
    """Return JSON-safe resolved parameters without serializing estimator objects."""
    parameters: dict[str, Any] = {}
    for key, value in estimator.get_params(deep=True).items():
        if value is None or isinstance(value, str | int | float | bool):
            parameters[key] = value
        elif isinstance(value, np.generic):
            parameters[key] = value.item()
        else:
            parameters[key] = repr(value)
    return parameters


def _target_frame(frame: pd.DataFrame, config: ProjectConfig) -> pd.DataFrame:
    if "raw_cpl" not in frame:
        raise TrainingContractError("Checkpoint does not contain raw_cpl for target construction.")
    raw = pd.to_numeric(frame["raw_cpl"], errors="coerce")
    if raw.isna().any() or not np.isfinite(raw.to_numpy(dtype=float)).all():
        raise TrainingContractError("raw_cpl contains missing or nonfinite values.")
    output = frame.copy()
    regression = raw.clip(lower=0, upper=config.targets.regression_cpl_cap_pawns)
    output[LOG_TARGET_COLUMN] = np.log1p(regression)
    labels = np.full(len(output), -1, dtype=int)
    for index, band in enumerate(config.targets.bands):
        mask = np.ones(len(output), dtype=bool)
        if band.minimum is not None:
            mask &= raw.to_numpy() >= band.minimum
        if band.maximum is not None:
            mask &= raw.to_numpy() < band.maximum
        labels[mask] = index
    if (labels < 0).any():
        raise TrainingContractError("CPL band definitions did not assign every row exactly once.")
    output[CLASS_COLUMN] = labels
    return output


def _load_predictors(checkpoint: Path, frame: pd.DataFrame) -> list[str]:
    metadata = json.loads((checkpoint / METADATA_NAME).read_text(encoding="utf-8"))
    manifest = json.loads((checkpoint / MANIFEST_NAME).read_text(encoding="utf-8"))
    csv = pd.read_csv(checkpoint / PREDICTOR_COLUMNS_NAME)
    if list(csv.columns) != ["column"]:
        raise TrainingContractError("Checkpoint feature_columns.csv must contain one 'column' field.")
    predictors = csv["column"].astype(str).tolist()
    manifest_columns = manifest.get("fen", []) + manifest.get("clock", []) + manifest.get("eval", [])
    if predictors != metadata.get("predictor_columns") or predictors != manifest_columns:
        raise TrainingContractError("Checkpoint predictor manifests disagree.")
    if not predictors or len(predictors) != len(set(predictors)):
        raise TrainingContractError("Checkpoint predictor manifest is empty or contains duplicates.")
    missing = [column for column in predictors if column not in frame.columns]
    if missing:
        raise TrainingContractError(f"Checkpoint is missing predictor columns: {', '.join(missing[:5])}")
    forbidden = {"raw_cpl", "pre_fen", "FEN", "MoveUCI", "game_id", "source_game_id", "Player", "Clock"}
    forbidden.update(column for column in frame.columns if column.startswith("Eval_"))
    overlap = forbidden.intersection(predictors)
    if overlap:
        raise TrainingContractError(f"Predictor manifest contains forbidden leakage fields: {sorted(overlap)}")
    values = frame[predictors].apply(pd.to_numeric, errors="coerce")
    # Strings that became NaN are invalid unless the original was already missing.
    invalid = values.isna() & ~frame[predictors].isna()
    if invalid.any().any():
        raise TrainingContractError("Predictor columns contain nonnumeric values.")
    if np.isinf(values.to_numpy(dtype=float)).any():
        raise TrainingContractError("Predictor columns contain infinite values.")
    return predictors


def assign_splits(frame: pd.DataFrame, config: ProjectConfig, split_file: Path | None = None) -> pd.DataFrame:
    """Assign or validate exact, deterministic, game-disjoint partitions."""
    if "game_id" not in frame or "source_game_id" not in frame:
        raise TrainingContractError("Checkpoint requires game_id and source_game_id for split safety.")
    aliases = frame.groupby("source_game_id")["game_id"].nunique()
    if (aliases > 1).any():
        raise TrainingContractError("A source_game_id maps to more than one game_id.")
    source_aliases = frame.groupby("game_id")["source_game_id"].nunique()
    if (source_aliases > 1).any():
        raise TrainingContractError("A game_id maps to more than one source_game_id.")
    game_ids = sorted(pd.unique(frame["game_id"]))
    if len(game_ids) != config.split.total_games:
        raise TrainingContractError(
            f"Checkpoint has {len(game_ids)} games; configuration requires {config.split.total_games}."
        )
    if split_file is None:
        shuffled = np.random.default_rng(config.split.random_seed).permutation(game_ids)
        counts = (config.split.train_games, config.split.calibration_games, config.split.test_games)
        assignments = np.repeat(SPLITS, counts)
        split_data = pd.DataFrame({"game_id": shuffled, SPLIT_COLUMN: assignments})
    else:
        split_data = pd.read_csv(split_file)
        if list(split_data.columns) != ["game_id", SPLIT_COLUMN]:
            raise TrainingContractError("Saved split must contain game_id and preassigned_data_split columns.")
        if split_data["game_id"].duplicated().any() or set(split_data["game_id"]) != set(game_ids):
            raise TrainingContractError("Saved split does not cover checkpoint games exactly once.")
        if not set(split_data[SPLIT_COLUMN]).issubset(SPLITS):
            raise TrainingContractError("Saved split contains an unsupported partition name.")
        expected = dict(zip(SPLITS, (config.split.train_games, config.split.calibration_games, config.split.test_games)))
        if split_data[SPLIT_COLUMN].value_counts().to_dict() != expected:
            raise TrainingContractError("Saved split counts do not match the configuration.")
    output = frame.merge(split_data, on="game_id", how="left", validate="many_to_one")
    if output[SPLIT_COLUMN].isna().any():
        raise TrainingContractError("Split assignment left checkpoint rows unassigned.")
    return output


def _require_classes(frame: pd.DataFrame, config: ProjectConfig) -> None:
    expected = set(range(len(config.targets.bands)))
    for split in ("train", "calibration"):
        observed = set(frame.loc[frame[SPLIT_COLUMN] == split, CLASS_COLUMN])
        if observed != expected:
            missing = [config.targets.bands[i].name for i in sorted(expected - observed)]
            raise TrainingContractError(f"{split} split is missing CPL classes: {', '.join(missing)}")


def _metrics(
    y_log: np.ndarray, raw_cpl: np.ndarray, predicted_log: np.ndarray, cap: float
) -> dict[str, float]:
    predicted_cpl = np.clip(np.expm1(predicted_log), 0, cap)
    actual_cpl = np.clip(raw_cpl, 0, cap)
    return {
        "log_mae": float(mean_absolute_error(y_log, predicted_log)),
        "log_rmse": float(mean_squared_error(y_log, predicted_log) ** 0.5),
        "log_r2": float(r2_score(y_log, predicted_log)),
        "capped_cpl_mae": float(mean_absolute_error(actual_cpl, predicted_cpl)),
        "capped_cpl_rmse": float(mean_squared_error(actual_cpl, predicted_cpl) ** 0.5),
        "capped_cpl_r2": float(r2_score(actual_cpl, predicted_cpl)),
    }


def _classification_metrics(y: np.ndarray, probabilities: np.ndarray, names: list[str]) -> tuple[dict[str, Any], pd.DataFrame]:
    predicted = probabilities.argmax(axis=1)
    result: dict[str, Any] = {
        "log_loss": float(log_loss(y, probabilities, labels=np.arange(len(names)))),
        "accuracy": float(accuracy_score(y, predicted)),
        "macro_f1": float(f1_score(y, predicted, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y, predicted, labels=np.arange(len(names))).tolist(),
    }
    rows: list[dict[str, Any]] = []
    precision, recall, f1, support = precision_recall_fscore_support(
        y, predicted, labels=np.arange(len(names)), zero_division=0
    )
    for index, name in enumerate(names):
        binary = (y == index).astype(int)
        row: dict[str, Any] = {
            "band": name, "precision": float(precision[index]), "recall": float(recall[index]),
            "f1": float(f1[index]), "support": int(support[index]),
            "brier": float(brier_score_loss(binary, probabilities[:, index])),
        }
        try:
            row["roc_auc"] = float(roc_auc_score(binary, probabilities[:, index]))
            row["average_precision"] = float(average_precision_score(binary, probabilities[:, index]))
        except ValueError as exc:
            row["roc_auc"] = None
            row["average_precision"] = None
            row["undefined_reason"] = str(exc)
        rows.append(row)
    return result, pd.DataFrame(rows)


def _calibration_data(y: np.ndarray, probabilities: np.ndarray, names: list[str], kind: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for index, name in enumerate(names):
        observed, predicted = calibration_curve(y == index, probabilities[:, index], n_bins=10, strategy="uniform")
        for bin_index, (actual, estimate) in enumerate(zip(observed, predicted)):
            rows.append({"probability_type": kind, "band": name, "bin": bin_index, "mean_predicted": estimate, "fraction_positive": actual})
    return pd.DataFrame(rows)


def _plot_calibration(data: pd.DataFrame, destination: Path) -> None:
    figure, axis = plt.subplots(figsize=(8, 6))
    for (kind, band), subset in data.groupby(["probability_type", "band"]):
        axis.plot(subset["mean_predicted"], subset["fraction_positive"], marker="o", label=f"{band} ({kind})")
    axis.plot([0, 1], [0, 1], "k--", label="ideal")
    axis.set(xlabel="Mean predicted probability", ylabel="Observed frequency", xlim=(0, 1), ylim=(0, 1))
    axis.legend(fontsize="small", ncol=2)
    figure.tight_layout()
    figure.savefig(destination, dpi=160)
    plt.close(figure)


def _artifact_manifest(directory: Path) -> dict[str, str]:
    return {path.name: sha256_file(path) for path in sorted(directory.iterdir()) if path.is_file() and path.name != "artifact_manifest.json"}


def load_model_run(directory: Path) -> tuple[Any, Any, Any, list[str], list[str]]:
    """Load a completed run and verify its self-contained artifact manifest."""
    directory = directory.resolve()
    completion = json.loads((directory / "completion.json").read_text(encoding="utf-8"))
    if completion.get("status") != "complete":
        raise TrainingContractError("Model run is not complete.")
    manifest = json.loads((directory / "artifact_manifest.json").read_text(encoding="utf-8"))
    if any(not (directory / name).is_file() or sha256_file(directory / name) != digest for name, digest in manifest.items()):
        raise TrainingContractError("Model run artifact is missing or corrupt.")
    features = pd.read_csv(directory / "feature_columns.csv")["column"].tolist()
    classes = json.loads((directory / "class_order.json").read_text(encoding="utf-8"))
    return (
        joblib.load(directory / "regression_model.joblib"),
        joblib.load(directory / "classification_raw_model.joblib"),
        joblib.load(directory / "classification_calibrated_model.joblib"),
        features, classes,
    )


def predict_run(directory: Path, features: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    regression, _, calibrated, columns, _ = load_model_run(directory)
    if features.columns.tolist() != columns:
        raise TrainingContractError("Prediction features must match saved training order exactly.")
    values = features.apply(pd.to_numeric, errors="coerce")
    if np.isinf(values.to_numpy(dtype=float)).any():
        raise TrainingContractError("Prediction features contain infinite values.")
    return regression.predict(values), calibrated.predict_proba(values)


def _latency_ms(regressor: Any, calibrator: Any, row: pd.DataFrame) -> dict[str, float]:
    """Measure warmed precomputed-feature prediction latency, excluding model load and FEN work."""
    for _ in range(10):
        regressor.predict(row)
        calibrator.predict_proba(row)
    regression, classification = [], []
    for _ in range(100):
        started = time.perf_counter()
        regressor.predict(row)
        regression.append((time.perf_counter() - started) * 1000)
        started = time.perf_counter()
        calibrator.predict_proba(row)
        classification.append((time.perf_counter() - started) * 1000)
    return {
        "measurement": "warmed feature-row prediction latency; excludes loading and FEN extraction",
        "regression_median_ms": float(np.median(regression)), "regression_p95_ms": float(np.percentile(regression, 95)),
        "classification_median_ms": float(np.median(classification)), "classification_p95_ms": float(np.percentile(classification, 95)),
    }


def _markdown_table(frame: pd.DataFrame) -> str:
    """Render a compact Markdown table without requiring the optional tabulate package."""
    columns = frame.columns.tolist()
    if not columns:
        return "No results."
    values = frame.fillna("").astype(str)
    header = "| " + " | ".join(columns) + " |"
    divider = "| " + " | ".join("---" for _ in columns) + " |"
    rows = ["| " + " | ".join(row.replace("|", "\\|") for row in values.iloc[index]) + " |" for index in range(len(values))]
    return "\n".join([header, divider, *rows])


def _peak_memory_bytes() -> int | None:
    """Read the Windows process peak working set without an extra dependency."""
    if platform.system() != "Windows":
        return None
    class ProcessMemoryCountersEx(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_ulong), ("page_fault_count", ctypes.c_ulong),
            ("peak_working_set_size", ctypes.c_size_t), ("working_set_size", ctypes.c_size_t),
            ("quota_peak_paged_pool_usage", ctypes.c_size_t), ("quota_paged_pool_usage", ctypes.c_size_t),
            ("quota_peak_non_paged_pool_usage", ctypes.c_size_t), ("quota_non_paged_pool_usage", ctypes.c_size_t),
            ("pagefile_usage", ctypes.c_size_t), ("peak_pagefile_usage", ctypes.c_size_t),
            ("private_usage", ctypes.c_size_t),
        ]
    counters = ProcessMemoryCountersEx()
    counters.cb = ctypes.sizeof(counters)
    success = ctypes.WinDLL("psapi").GetProcessMemoryInfo(
        ctypes.WinDLL("kernel32").GetCurrentProcess(), ctypes.byref(counters), counters.cb
    )
    return int(counters.peak_working_set_size) if success else None


def train_checkpoint(
    checkpoint: Path, config: ProjectConfig, *, split_file: Path | None = None,
    model_family: str | None = None,
) -> Path:
    """Train and atomically save a timestamped, self-verifying model run."""
    checkpoint = checkpoint.resolve()
    try:
        frame = load_checkpoint(checkpoint, config)
    except CheckpointCompatibilityError as exc:
        raise TrainingContractError(str(exc)) from exc
    predictors = _load_predictors(checkpoint, frame)
    frame = _target_frame(frame, config)
    frame = assign_splits(frame, config, split_file)
    _require_classes(frame, config)
    names = [band.name for band in config.targets.bands]
    family = model_family or config.model.family
    if family not in MODEL_FAMILIES:
        raise TrainingContractError(f"Unsupported baseline model family: {family}")
    root = config.paths.model_runs_dir
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%SZ")
    family_slug = family.replace("-", "_")
    final = root / f"{stamp}__{family_slug}"
    suffix = 2
    while final.exists():
        final = root / f"{stamp}__{family_slug}_{suffix}"
        suffix += 1
    temporary = Path(tempfile.mkdtemp(prefix=".training-", dir=root))
    started = time.monotonic()
    try:
        train = frame.loc[frame[SPLIT_COLUMN] == "train"]
        calibration = frame.loc[frame[SPLIT_COLUMN] == "calibration"]
        test = frame.loc[frame[SPLIT_COLUMN] == "test"]
        X_train, X_calibration, X_test = train[predictors], calibration[predictors], test[predictors]
        regressor, classifier, preset = build_estimators(family, config)
        timings: dict[str, float] = {}
        with threadpool_limits(limits=config.runtime.worker_threads):
            with warnings.catch_warnings(record=True) as captured:
                warnings.simplefilter("always")
                stage = time.monotonic()
                regressor.fit(X_train, train[LOG_TARGET_COLUMN])
                timings["regression_fit_seconds"] = time.monotonic() - stage
                stage = time.monotonic()
                classifier.fit(X_train, train[CLASS_COLUMN])
                timings["classification_fit_seconds"] = time.monotonic() - stage
            warning_messages = [str(item.message) for item in captured]
            stage = time.monotonic()
            calibrator = CalibratedClassifierCV(FrozenEstimator(classifier), method="sigmoid").fit(
                X_calibration, calibration[CLASS_COLUMN]
            )
            timings["calibration_fit_seconds"] = time.monotonic() - stage
        stage = time.monotonic()
        regression_prediction = regressor.predict(X_test)
        raw_probability = classifier.predict_proba(X_test)
        calibrated_probability = calibrator.predict_proba(X_test)
        timings["evaluation_seconds"] = time.monotonic() - stage
        if not np.isfinite(regression_prediction).all() or not np.isfinite(raw_probability).all() or not np.isfinite(calibrated_probability).all():
            raise TrainingContractError("Model produced nonfinite predictions.")
        if not np.allclose(calibrated_probability.sum(axis=1), 1.0):
            raise TrainingContractError("Calibrated probabilities do not sum to one.")
        regression_metrics = _metrics(
            test[LOG_TARGET_COLUMN].to_numpy(),
            test["raw_cpl"].to_numpy(),
            regression_prediction,
            config.targets.regression_cpl_cap_pawns,
        )
        raw_metrics, raw_band_metrics = _classification_metrics(test[CLASS_COLUMN].to_numpy(), raw_probability, names)
        calibrated_metrics, calibrated_band_metrics = _classification_metrics(test[CLASS_COLUMN].to_numpy(), calibrated_probability, names)
        calibration_data = pd.concat([
            _calibration_data(test[CLASS_COLUMN].to_numpy(), raw_probability, names, "raw"),
            _calibration_data(test[CLASS_COLUMN].to_numpy(), calibrated_probability, names, "calibrated"),
        ], ignore_index=True)
        pd.DataFrame({"column": predictors}).to_csv(temporary / "feature_columns.csv", index=False)
        frame[["game_id", SPLIT_COLUMN]].drop_duplicates().sort_values("game_id").to_csv(temporary / "split_game_ids.csv", index=False)
        _write_json(temporary / "class_order.json", names)
        stage = time.monotonic()
        joblib.dump(regressor, temporary / "regression_model.joblib")
        joblib.dump(classifier, temporary / "classification_raw_model.joblib")
        joblib.dump(calibrator, temporary / "classification_calibrated_model.joblib")
        timings["serialization_seconds"] = time.monotonic() - stage
        _write_json(temporary / "regression_metrics.json", regression_metrics)
        _write_json(temporary / "classification_metrics.json", {"raw": raw_metrics, "calibrated": calibrated_metrics})
        raw_band_metrics.assign(probability_type="raw").to_csv(temporary / "classification_band_metrics.csv", index=False)
        calibrated_band_metrics.assign(probability_type="calibrated").to_csv(temporary / "classification_band_metrics_calibrated.csv", index=False)
        calibration_data.to_csv(temporary / "calibration_curve_test.csv", index=False)
        _plot_calibration(calibration_data, temporary / "calibration_curve_test.png")
        predictions = test[["game_id", "ply_number", "raw_cpl", LOG_TARGET_COLUMN, CLASS_COLUMN]].copy()
        predictions["predicted_log_cpl"] = regression_prediction
        predictions["predicted_capped_cpl"] = np.clip(np.expm1(regression_prediction), 0, config.targets.regression_cpl_cap_pawns)
        for index, name in enumerate(names):
            predictions[f"raw_probability_{name}"] = raw_probability[:, index]
            predictions[f"calibrated_probability_{name}"] = calibrated_probability[:, index]
        predictions.to_csv(temporary / "held_out_predictions.csv", index=False)
        split_counts = {split: {"games": int(frame.loc[frame[SPLIT_COLUMN] == split, "game_id"].nunique()), "rows": int((frame[SPLIT_COLUMN] == split).sum()), "class_counts": frame.loc[frame[SPLIT_COLUMN] == split, CLASS_COLUMN].value_counts().sort_index().to_dict()} for split in SPLITS}
        checkpoint_metadata = json.loads((checkpoint / METADATA_NAME).read_text(encoding="utf-8"))
        metadata = {
            "run_version": RUN_VERSION, "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "model_family": family, "checkpoint": {"path": str(checkpoint), "sha256": sha256_file(checkpoint / checkpoint_metadata["checkpoint_file"]), "extraction_fingerprint": checkpoint_metadata["extraction_fingerprint"]},
            "feature_count": len(predictors), "class_order": names, "target": {"regression_cpl_cap_pawns": config.targets.regression_cpl_cap_pawns, "bands": [asdict(band) for band in config.targets.bands]},
            "split": asdict(config.split), "runtime": {"worker_threads": config.runtime.worker_threads, "device": config.runtime.device},
            "preset": preset, "regression_parameters": _resolved_parameters(regressor),
            "classification_parameters": _resolved_parameters(classifier), "tuning_enabled": False,
            "sklearn_version": sklearn.__version__, "python": platform.python_version(), "split_counts": split_counts,
            "timings": timings, "warnings": warning_messages,
            "peak_process_working_set_bytes": _peak_memory_bytes(),
            "feature_row_prediction_latency": _latency_ms(regressor, calibrator, X_test.iloc[[0]]),
            "model_size_bytes": {name: (temporary / name).stat().st_size for name in ("regression_model.joblib", "classification_raw_model.joblib", "classification_calibrated_model.joblib")},
            "elapsed_seconds": time.monotonic() - started,
        }
        _write_json(temporary / "training_config.json", metadata)
        _write_json(temporary / "completion.json", {"status": "complete"})
        _write_json(temporary / "artifact_manifest.json", _artifact_manifest(temporary))
        load_model_run(temporary)
        temporary.replace(final)
    except Exception as exc:
        _write_json(temporary / "completion.json", {"status": "failed", "error": f"{type(exc).__name__}: {exc}"})
        failed = root / f"{stamp}__{family_slug}_failed"
        temporary.replace(failed)
        raise
    return final


def _baseline_worker(
    checkpoint: Path, config: ProjectConfig, split_file: Path | None, family: str, result: Any
) -> None:
    """Run one baseline in an isolated process so its peak memory is attributable."""
    try:
        result.put({"status": "complete", "run": str(train_checkpoint(
            checkpoint, config, split_file=split_file, model_family=family
        ))})
    except Exception as exc:  # noqa: BLE001 - return third-party errors to the suite report.
        result.put({"status": "failed", "reason": f"{type(exc).__name__}: {exc}"})


def benchmark_baselines(
    checkpoint: Path, config: ProjectConfig, *, split_file: Path | None = None,
    families: tuple[str, ...] = MODEL_FAMILIES, time_budget_minutes: float = 15.0,
    progress: ProgressCallback | None = None,
) -> tuple[Path, bool]:
    """Run sequential fixed baselines and write a descriptive, reproducible comparison."""
    if time_budget_minutes <= 0:
        raise TrainingContractError("time budget must be positive.")
    selected = tuple(dict.fromkeys(families))
    unknown = sorted(set(selected) - set(MODEL_FAMILIES))
    if not selected or unknown:
        raise TrainingContractError("Baseline models must be nonempty supported family names.")
    # Validate compatibility before producing any suite artifact.
    try:
        frame = load_checkpoint(checkpoint.resolve(), config)
    except CheckpointCompatibilityError as exc:
        raise TrainingContractError(str(exc)) from exc
    _load_predictors(checkpoint.resolve(), frame)
    assigned = assign_splits(_target_frame(frame, config), config, split_file)
    _require_classes(assigned, config)
    root = config.paths.results_dir / "comparisons"
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%SZ")
    suite = root / f"{stamp}__cpu_baselines"
    suite.mkdir()
    # Persist one exact split assignment for all workers; release the large parent frames.
    split_file = suite / "split_game_ids.csv"
    assigned[["game_id", SPLIT_COLUMN]].drop_duplicates().sort_values("game_id").to_csv(
        split_file, index=False,
    )
    del frame, assigned
    started = time.monotonic()
    deadline = started + time_budget_minutes * 60
    records: list[dict[str, Any]] = []
    band_records: list[dict[str, Any]] = []
    completed: list[str] = []
    status = "complete"
    for family in selected:
        if progress:
            progress({"phase": "benchmark_family", "family": family,
                      "completed_families": len(completed), "total_families": len(selected),
                      "comparison": str(suite)})
        if time.monotonic() >= deadline:
            records.append({"model_family": family, "status": "unstarted", "reason": "suite time budget exhausted"})
            status = "incomplete"
            continue
        result: Any = multiprocessing.get_context("spawn").Queue()
        worker = multiprocessing.get_context("spawn").Process(
            target=_baseline_worker, args=(checkpoint, config, split_file, family, result)
        )
        worker.start()
        worker.join(max(0, deadline - time.monotonic()))
        if worker.is_alive():
            worker.terminate()
            worker.join()
            records.append({"model_family": family, "status": "timed_out", "reason": "suite time budget exhausted"})
            status = "incomplete"
            result.close()
            worker.close()
            continue
        try:
            outcome = result.get(timeout=1)
            if outcome["status"] != "complete":
                raise TrainingContractError(outcome["reason"])
            run = Path(outcome["run"])
            metadata = json.loads((run / "training_config.json").read_text(encoding="utf-8"))
            classification = json.loads((run / "classification_metrics.json").read_text(encoding="utf-8"))
            regression = json.loads((run / "regression_metrics.json").read_text(encoding="utf-8"))
            record = {
                "model_family": family, "status": "complete", "model_run": str(run),
                "elapsed_seconds": metadata["elapsed_seconds"], **regression,
                "raw_log_loss": classification["raw"]["log_loss"],
                "calibrated_log_loss": classification["calibrated"]["log_loss"],
                "calibrated_accuracy": classification["calibrated"]["accuracy"],
                "calibrated_macro_f1": classification["calibrated"]["macro_f1"],
                "model_size_bytes": sum(metadata["model_size_bytes"].values()),
                "prediction_median_ms": metadata["feature_row_prediction_latency"]["classification_median_ms"],
                "prediction_p95_ms": metadata["feature_row_prediction_latency"]["classification_p95_ms"],
            }
            records.append(record)
            bands = pd.read_csv(run / "classification_band_metrics_calibrated.csv")
            band_records.extend(bands.assign(model_family=family).to_dict("records"))
            completed.append(family)
        except (TrainingContractError, OSError, queue.Empty, ValueError) as exc:
            records.append({"model_family": family, "status": "failed", "reason": f"{type(exc).__name__}: {exc}"})
            status = "incomplete"
        finally:
            result.close()
            worker.close()
        pd.DataFrame(records).to_csv(suite / "baseline_comparison.csv", index=False)
    comparison = pd.DataFrame(records)
    comparison.to_csv(suite / "baseline_comparison.csv", index=False)
    pd.DataFrame(band_records).to_csv(suite / "baseline_band_comparison.csv", index=False)
    lines = ["# CPU baseline comparison", "", "Descriptive smoke evidence only; it does not select a winning model.", "", _markdown_table(comparison)]
    (suite / "baseline_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    disk = shutil.disk_usage(config.paths.project_root)
    _write_json(suite / "suite_metadata.json", {
        "status": status, "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "checkpoint": str(checkpoint.resolve()), "split_file": str(split_file.resolve()) if split_file else None,
        "families": list(selected), "completed_families": completed, "time_budget_minutes": time_budget_minutes,
        "elapsed_seconds": time.monotonic() - started,
        "environment": {"cpu_count": __import__("os").cpu_count(), "free_storage_bytes": disk.free,
                        "worker_threads": config.runtime.worker_threads, "device": config.runtime.device,
                        "python": platform.python_version()},
    })
    return suite, status == "complete"

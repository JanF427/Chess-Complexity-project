"""Game-disjoint CPU baseline training and persisted run contracts."""

from __future__ import annotations

import ctypes
import json
import math
import multiprocessing
import platform
import queue
import subprocess
import sys
import tempfile
import time
import uuid
import warnings
from dataclasses import asdict, dataclass, replace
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
    fingerprint,
    load_checkpoint,
    predictor_columns,
    sha256_file,
)
from chess_complexity.config import ProjectConfig, TrainingFeatures, validate_config
from chess_complexity.data.scored import ELIGIBLE, SOURCE_SPLIT
from chess_complexity.features.clock import CLOCK_FEATURE_COLUMNS
from chess_complexity.maia.features import EXTENSION_COLUMNS, MAIA_COLUMNS, RATING_COLUMNS
from chess_complexity.modeling.history import HistoryPlan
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
CLASSIFICATION_STRATEGIES = ("multiclass", "one-vs-rest")
INNER_SPLIT_SEED = 44
INNER_SPLIT_COUNTS = (15_955, 2_000, 2_000)


class TrainingContractError(ValueError):
    """Raised when a checkpoint, split, or saved model cannot be used safely."""


def filter_pre_move_clock(frame: pd.DataFrame, minimum_seconds: float = 30.0) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Keep only known pre-move clocks at or above a declared population boundary."""
    if not math.isfinite(minimum_seconds) or minimum_seconds < 0:
        raise TrainingContractError("Minimum pre-move clock must be finite and nonnegative.")
    if "own_pre_move_clock_seconds" not in frame:
        raise TrainingContractError("Clock-filtered training requires own_pre_move_clock_seconds.")
    clock = pd.to_numeric(frame["own_pre_move_clock_seconds"], errors="coerce")
    kept = frame.loc[clock.ge(minimum_seconds)].copy()
    if kept.empty:
        raise TrainingContractError("Clock filter removed every training row.")
    counts = {split: {
        "assigned_games": int(frame.loc[frame[SPLIT_COLUMN] == split, "game_id"].nunique()),
        "retained_games": int(kept.loc[kept[SPLIT_COLUMN] == split, "game_id"].nunique()),
        "assigned_rows": int((frame[SPLIT_COLUMN] == split).sum()),
        "retained_rows": int((kept[SPLIT_COLUMN] == split).sum()),
    } for split in SPLITS}
    return kept, {"minimum_pre_move_seconds": float(minimum_seconds), "missing": "excluded", "counts": counts}


def _selector_column(config: ProjectConfig) -> str | None:
    return ELIGIBLE if config.source_format == "maia_stockfish" else config.training_row_selector_column


def _apply_training_row_selector(frame: pd.DataFrame, config: ProjectConfig) -> pd.DataFrame:
    """Restrict model rows while retaining complete games in the checkpoint for Maia context."""
    column = _selector_column(config)
    if column is None:
        return frame
    if column not in frame:
        raise TrainingContractError(f"Configured training-row selector is missing: {column}.")
    selected = frame[column]
    if selected.isna().any() or not selected.isin([True, False, 0, 1]).all():
        raise TrainingContractError("Training-row selector must contain only true/false values.")
    output = frame.loc[selected.astype(bool)].copy()
    if output.empty:
        raise TrainingContractError("Training-row selector removed every row.")
    return output


def _pipeline(estimator: Any, *, scale: bool = False) -> Pipeline:
    steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
    ]
    if scale:
        steps.append(("scaler", StandardScaler()))
    steps.append(("estimator", estimator))
    return Pipeline(steps)


def build_estimators(
    family: str, config: ProjectConfig, *, regression_parameters: dict[str, Any] | None = None,
    classification_parameters: dict[str, Any] | None = None,
) -> tuple[Any, Any, dict[str, Any]]:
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
        common = {"n_estimators": 100, "learning_rate": 0.1, "num_leaves": 31,
                  "random_state": seed, "n_jobs": workers, "verbosity": -1}
        regression = {**common, **(regression_parameters or {})}
        classification = {**common, **(classification_parameters or {})}
        forbidden = {"objective", "random_state", "n_jobs", "verbosity"}
        if forbidden.intersection(regression_parameters or {}) or forbidden.intersection(classification_parameters or {}):
            raise TrainingContractError("LightGBM tuning parameters cannot override objective or runtime controls.")
        return (LGBMRegressor(objective="regression", **regression),
                LGBMClassifier(objective="multiclass", **classification),
                {"regression": regression, "classification": classification})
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


def _lightgbm_binary_estimator(config: ProjectConfig) -> Any:
    try:
        from lightgbm import LGBMClassifier
    except ImportError as exc:
        raise TrainingContractError("lightgbm is unavailable; install the cpu extra.") from exc
    return LGBMClassifier(
        objective="binary", n_estimators=100, learning_rate=0.1, num_leaves=31,
        random_state=config.random_seed, n_jobs=config.runtime.worker_threads, verbosity=-1,
    )


def _normalize_probabilities(probabilities: np.ndarray, classes: int = 5) -> np.ndarray:
    values = np.asarray(probabilities, dtype=float)
    if (values.ndim != 2 or values.shape[1] != classes or not np.isfinite(values).all()
            or (values < 0).any() or (values > 1).any()):
        raise TrainingContractError("Independent probabilities must be finite and bounded.")
    totals = values.sum(axis=1, keepdims=True)
    if not np.isfinite(totals).all() or (totals <= 0).any():
        raise TrainingContractError("Independent probabilities contain a zero-sum row.")
    return values / totals


def _ovr_targets(targets: Any, rows: int, classes: np.ndarray) -> np.ndarray:
    y = np.asarray(targets)
    if y.shape != (rows,) or not np.isin(y, classes).all():
        raise TrainingContractError("One-vs-rest targets must contain one valid class label per feature row.")
    for index in classes:
        if set(np.unique(y == index)) != {False, True}:
            raise TrainingContractError(f"One-vs-rest data lacks both classes for band {index}.")
    return y


def _ovr_features(features: pd.DataFrame, columns: Any = None) -> pd.DataFrame:
    if not isinstance(features, pd.DataFrame) or features.columns.has_duplicates:
        raise TrainingContractError("One-vs-rest features require a DataFrame with unique columns.")
    if columns is not None and features.columns.tolist() != list(columns):
        raise TrainingContractError("One-vs-rest features must match fitted feature order exactly.")
    return _numeric_features(features)


class OneVsRestLightGBM:
    """Five binary LightGBM models with normalized common-interface probabilities."""

    def __init__(self, config: ProjectConfig, classes: int = 5):
        self.config = config
        self.classes_ = np.arange(classes)
        self.estimators_: list[Any] = []

    def fit(self, features: pd.DataFrame, targets: Any,
            progress: ProgressCallback | None = None) -> OneVsRestLightGBM:
        features = _ovr_features(features)
        y = _ovr_targets(targets, len(features), self.classes_)
        self.feature_names_in_ = np.asarray(features.columns, dtype=object)
        self.n_features_in_ = len(self.feature_names_in_)
        self.estimators_ = []
        for index in self.classes_:
            if progress:
                progress({"phase": "classification_fit", "binary_class": int(index)})
            binary = (y == index).astype(int)
            if set(np.unique(binary)) != {0, 1}:
                raise TrainingContractError(f"One-vs-rest training lacks both classes for band {index}.")
            estimator = _lightgbm_binary_estimator(self.config)
            estimator.fit(features, binary)
            self.estimators_.append(estimator)
        return self

    def predict_independent_proba(self, features: pd.DataFrame) -> np.ndarray:
        if len(self.estimators_) != len(self.classes_):
            raise TrainingContractError("One-vs-rest classifier is not fitted.")
        features = _ovr_features(features, self.feature_names_in_)
        if any(list(estimator.classes_) != [0, 1] for estimator in self.estimators_):
            raise TrainingContractError("One-vs-rest binary class-column order is invalid.")
        probabilities = np.column_stack([
            estimator.predict_proba(features)[:, 1] for estimator in self.estimators_
        ])
        _normalize_probabilities(probabilities)
        return probabilities

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        return _normalize_probabilities(self.predict_independent_proba(features))

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        return {
            "strategy": "one-vs-rest", "base_family": "lightgbm", "classes": len(self.classes_),
            "n_estimators": 100, "learning_rate": 0.1, "num_leaves": 31,
            "random_state": self.config.random_seed, "n_jobs": self.config.runtime.worker_threads,
        }


class OneVsRestCalibrator:
    """Frozen sigmoid calibrators for each binary one-vs-rest model."""

    def __init__(self, classifier: OneVsRestLightGBM):
        self.classifier = classifier
        self.classes_ = classifier.classes_
        self.calibrators_: list[Any] = []
        self.feature_names_in_ = getattr(classifier, "feature_names_in_", None)
        self.n_features_in_ = getattr(classifier, "n_features_in_", None)

    def fit(self, features: pd.DataFrame, targets: Any,
            progress: ProgressCallback | None = None) -> OneVsRestCalibrator:
        if len(self.classifier.estimators_) != len(self.classes_):
            raise TrainingContractError("One-vs-rest classifier is not fitted.")
        features = _ovr_features(features, self.feature_names_in_)
        y = _ovr_targets(targets, len(features), self.classes_)
        indices = np.arange(len(features))
        self.calibrators_ = []
        for index, estimator in zip(self.classes_, self.classifier.estimators_, strict=True):
            if progress:
                progress({"phase": "calibration_fit", "binary_class": int(index)})
            binary = (y == index).astype(int)
            if set(np.unique(binary)) != {0, 1}:
                raise TrainingContractError(f"One-vs-rest calibration lacks both classes for band {index}.")
            calibrator = CalibratedClassifierCV(
                FrozenEstimator(estimator), method="sigmoid", cv=[(indices, indices)], ensemble=False,
            ).fit(features, binary)
            self.calibrators_.append(calibrator)
        return self

    def predict_independent_proba(self, features: pd.DataFrame) -> np.ndarray:
        if len(self.calibrators_) != len(self.classes_):
            raise TrainingContractError("One-vs-rest calibrator is not fitted.")
        features = _ovr_features(features, self.feature_names_in_)
        if any(list(calibrator.classes_) != [0, 1] for calibrator in self.calibrators_):
            raise TrainingContractError("One-vs-rest binary class-column order is invalid.")
        probabilities = np.column_stack([
            calibrator.predict_proba(features)[:, 1] for calibrator in self.calibrators_
        ])
        _normalize_probabilities(probabilities)
        return probabilities

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        return _normalize_probabilities(self.predict_independent_proba(features))

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        return {"strategy": "one-vs-rest", "method": "sigmoid", "classes": len(self.classes_)}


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
    resolved = (estimator.get_all_params() if hasattr(estimator, "get_all_params")
                else estimator.get_params(deep=True))
    for key, value in resolved.items():
        if value is None or isinstance(value, str | int | float | bool):
            parameters[key] = value
        elif isinstance(value, np.generic):
            parameters[key] = value.item()
        else:
            parameters[key] = repr(value)
    if hasattr(estimator, "get_booster"):
        parameters["fitted_booster_config"] = json.loads(estimator.get_booster().save_config())
    if hasattr(estimator, "booster_"):
        parameters["fitted_booster_parameters"] = estimator.booster_.params
    if isinstance(estimator, OneVsRestLightGBM):
        parameters["binary_estimators"] = [_resolved_parameters(model) for model in estimator.estimators_]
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
    memberships = np.zeros(len(output), dtype=int)
    for index, band in enumerate(config.targets.bands):
        mask = np.ones(len(output), dtype=bool)
        if band.minimum is not None:
            mask &= raw.to_numpy() >= band.minimum
        if band.maximum is not None:
            mask &= raw.to_numpy() < band.maximum
        labels[mask] = index
        memberships += mask
    if (memberships != 1).any():
        raise TrainingContractError("CPL band definitions did not assign every row exactly once.")
    output[CLASS_COLUMN] = labels
    return output


def select_predictors(
    groups: dict[str, list[str]], switches: TrainingFeatures, *, has_extension: bool,
) -> tuple[list[str], list[str], dict[str, bool]]:
    """Keep the original order within each validated source, independent of TOML key order."""
    if has_extension and "maia" in groups:
        raise TrainingContractError("A scored CSV checkpoint cannot be combined with a Maia extension.")
    base = {
        "use_fen": groups["fen"], "use_clock": groups["clock"], "use_stockfish": groups["eval"],
        "use_ratings": groups.get("ratings", []), "use_maia": groups.get("maia", []),
        "use_maia_stockfish": groups.get("maia_stockfish", []),
    }
    extra = {
        "use_maia": MAIA_COLUMNS, "use_ratings": RATING_COLUMNS,
        "use_clock": CLOCK_FEATURE_COLUMNS,
    } if has_extension else {}
    requested_groups = asdict(switches)
    enabled = {"use_history": requested_groups.pop("use_history")}
    for key, requested in requested_groups.items():
        available = bool(base.get(key) or extra.get(key))
        if requested and not available:
            raise TrainingContractError(
                f"[training_features].{key} requires features missing from the checkpoint "
                "and supplied --feature-extension."
            )
        enabled[key] = available if requested is None else requested
    columns = [name for key, group in base.items() if enabled[key] for name in group]
    if enabled["use_maia"] or enabled["use_maia_stockfish"]:
        columns.extend(groups.get("omitted", []))
    additional = [name for key, group in extra.items() if enabled[key] for name in group]
    if not columns and not additional and not enabled["use_history"]:
        raise TrainingContractError("Select at least one available training feature group.")
    if additional and groups["clock"]:
        raise TrainingContractError(
            "The Maia extension already contains clock columns. Use a checkpoint "
            "extracted with [features].use_clock = false."
        )
    return columns, additional, enabled


def _load_predictors(checkpoint: Path, frame: pd.DataFrame) -> dict[str, list[str]]:
    metadata = json.loads((checkpoint / METADATA_NAME).read_text(encoding="utf-8"))
    manifest = json.loads((checkpoint / MANIFEST_NAME).read_text(encoding="utf-8"))
    csv = pd.read_csv(checkpoint / PREDICTOR_COLUMNS_NAME)
    if list(csv.columns) != ["column"]:
        raise TrainingContractError("Checkpoint feature_columns.csv must contain one 'column' field.")
    predictors = csv["column"].astype(str).tolist()
    try:
        manifest_columns = predictor_columns(manifest)
    except ValueError as exc:
        raise TrainingContractError("Checkpoint feature groups are invalid.") from exc
    if predictors != metadata.get("predictor_columns") or predictors != manifest_columns:
        raise TrainingContractError("Checkpoint predictor manifests disagree.")
    if not predictors or len(predictors) != len(set(predictors)):
        raise TrainingContractError("Checkpoint predictor manifest is empty or contains duplicates.")
    missing = [column for column in predictors if column not in frame.columns]
    if missing:
        raise TrainingContractError(f"Checkpoint is missing predictor columns: {', '.join(missing[:5])}")
    forbidden = {
        "raw_cpl", "pre_fen", "FEN", "MoveUCI", "game_id", "source_game_id", "Player", "Clock",
        "CPL", "Eval", "SearchTimeSec", SPLIT_COLUMN, CLASS_COLUMN, LOG_TARGET_COLUMN, SOURCE_SPLIT, ELIGIBLE,
    }
    forbidden.update(column for column in frame.columns if column.startswith(("Eval_", "played_")))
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
    return manifest


def assign_splits(frame: pd.DataFrame, config: ProjectConfig, split_file: Path | None = None) -> pd.DataFrame:
    """Assign or validate exact, deterministic, game-disjoint partitions."""
    if "game_id" not in frame or "source_game_id" not in frame:
        raise TrainingContractError("Checkpoint requires game_id and source_game_id for split safety.")
    for column in ("game_id", "source_game_id"):
        if frame[column].isna().any() or frame[column].astype(str).str.strip().eq("").any():
            raise TrainingContractError(f"Checkpoint {column} contains missing or blank identities.")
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
    fixed = None
    if config.source_format == "maia_stockfish":
        if SOURCE_SPLIT not in frame:
            raise TrainingContractError("Scored checkpoints require the original source_split.")
        source = frame[["game_id", SOURCE_SPLIT]].drop_duplicates().sort_values("game_id")
        if source.game_id.duplicated().any() or not source[SOURCE_SPLIT].isin(["train", "test"]).all():
            raise TrainingContractError("Invalid or conflicting scored game partitions.")
        test = source[SOURCE_SPLIT].eq("test")
        if int(test.sum()) != config.split.test_games:
            raise TrainingContractError("Original test game count differs from the configuration.")
        rng = np.random.default_rng(config.split.random_seed)
        calibration = rng.permutation(source.loc[~test, "game_id"].to_numpy())[:config.split.calibration_games]
        fixed = source.rename(columns={SOURCE_SPLIT: SPLIT_COLUMN})
        fixed.loc[fixed.game_id.isin(calibration), SPLIT_COLUMN] = "calibration"
    if split_file is None and fixed is not None:
        split_data = fixed
    elif split_file is None:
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
        if fixed is not None and not split_data.sort_values("game_id").reset_index(drop=True).equals(
            fixed.reset_index(drop=True)
        ):
            raise TrainingContractError("Saved split changes the source test games or calibration assignment.")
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
    predicted_cpl = np.expm1(np.clip(predicted_log, 0, np.log1p(cap)))
    actual_cpl = np.clip(raw_cpl, 0, cap)
    return {
        "log_mae": float(mean_absolute_error(y_log, predicted_log)),
        "log_rmse": float(mean_squared_error(y_log, predicted_log) ** 0.5),
        "log_r2": float(r2_score(y_log, predicted_log)),
        "capped_cpl_mae": float(mean_absolute_error(actual_cpl, predicted_cpl)),
        "capped_cpl_rmse": float(mean_squared_error(actual_cpl, predicted_cpl) ** 0.5),
        "capped_cpl_r2": float(r2_score(actual_cpl, predicted_cpl)),
    }


def _band_metrics(y: np.ndarray, probabilities: np.ndarray, names: list[str]) -> pd.DataFrame:
    """Per-band metrics that remain meaningful for independent binary scores."""
    if np.shape(probabilities) != (len(y), len(names)):
        raise TrainingContractError("Classification probabilities have an invalid shape.")
    if not np.isfinite(probabilities).all() or (probabilities < 0).any() or (probabilities > 1).any():
        raise TrainingContractError("Classification probabilities must be finite and bounded.")
    predicted = probabilities.argmax(axis=1)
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
        if len(np.unique(binary)) == 2:
            row["roc_auc"] = float(roc_auc_score(binary, probabilities[:, index]))
            row["average_precision"] = float(average_precision_score(binary, probabilities[:, index]))
        else:
            row["roc_auc"] = None
            row["average_precision"] = None
            row["undefined_reason"] = "Test partition lacks positive or negative examples for this band."
        rows.append(row)
    return pd.DataFrame(rows)


def _classification_metrics(y: np.ndarray, probabilities: np.ndarray, names: list[str]) -> tuple[dict[str, Any], pd.DataFrame]:
    if not np.allclose(probabilities.sum(axis=1), 1.0):
        raise TrainingContractError("Common-interface probabilities must sum to one.")
    predicted = probabilities.argmax(axis=1)
    result: dict[str, Any] = {
        "log_loss": float(log_loss(y, probabilities, labels=np.arange(len(names)))),
        "accuracy": float(accuracy_score(y, predicted)),
        "macro_f1": float(f1_score(y, predicted, labels=np.arange(len(names)), average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y, predicted, labels=np.arange(len(names))).tolist(),
    }
    return result, _band_metrics(y, probabilities, names)


def _natural_prior_adjustment(probabilities: np.ndarray, natural_prior: np.ndarray,
                              training_prior: np.ndarray) -> np.ndarray:
    """Move balanced-sample probabilities onto the calibration population prior."""
    if probabilities.ndim != 2 or probabilities.shape[1] != len(natural_prior):
        raise TrainingContractError("Probability and prior dimensions differ.")
    if (natural_prior <= 0).any() or (training_prior <= 0).any():
        raise TrainingContractError("Prior correction requires every class in train and calibration.")
    adjusted = probabilities * (natural_prior / training_prior)[None, :]
    adjusted /= adjusted.sum(axis=1, keepdims=True)
    if not np.isfinite(adjusted).all() or not np.allclose(adjusted.sum(axis=1), 1.0):
        raise TrainingContractError("Prior-corrected probabilities are invalid.")
    return adjusted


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
    required = {"completion.json", "training_config.json", "feature_columns.csv", "class_order.json",
                "regression_model.joblib", "classification_raw_model.joblib",
                "classification_calibrated_model.joblib"}
    if not isinstance(manifest, dict) or not required.issubset(manifest):
        raise TrainingContractError("Model run artifact manifest is incomplete.")
    if any(Path(name).name != name or '/' in name or '\\' in name for name in manifest):
        raise TrainingContractError("Model run artifact manifest contains an invalid path.")
    if any(not (directory / name).is_file() or sha256_file(directory / name) != digest for name, digest in manifest.items()):
        raise TrainingContractError("Model run artifact is missing or corrupt.")
    feature_manifest = pd.read_csv(directory / "feature_columns.csv")
    if list(feature_manifest.columns) != ["column"]:
        raise TrainingContractError("Invalid feature column manifest schema.")
    features = feature_manifest["column"].tolist()
    classes = json.loads((directory / "class_order.json").read_text(encoding="utf-8"))
    if (not features or any(not isinstance(name, str) or not name.strip() for name in features)
            or len(features) != len(set(features)) or not isinstance(classes, list)
            or len(classes) != 5 or any(not isinstance(name, str) or not name.strip() for name in classes)
            or len(set(classes)) != 5):
        raise TrainingContractError("Invalid feature or class order.")
    metadata = json.loads((directory / "training_config.json").read_text(encoding="utf-8"))
    if (metadata.get("class_order") != classes
            or [band.get("name") for band in metadata.get("target", {}).get("bands", [])] != classes
            or metadata.get("feature_count") != len(features)):
        raise TrainingContractError("Saved model metadata disagrees with feature or class manifests.")
    models = (
        joblib.load(directory / "regression_model.joblib"),
        joblib.load(directory / "classification_raw_model.joblib"),
        joblib.load(directory / "classification_calibrated_model.joblib"),
        features, classes,
    )
    for model in models[:3]:
        fitted = model
        fitted_names = None
        while fitted is not None:
            fitted_names = getattr(fitted, "feature_names_in_", None)
            if fitted_names is None:
                fitted_names = getattr(fitted, "feature_names_", None)
            if fitted_names is not None:
                break
            fitted = getattr(fitted, "estimator", None)
        # CatBoost retains native feature_names_ across joblib reload but resets
        # its sklearn n_features_in_ attribute to zero; use the native schema.
        if fitted_names is None and getattr(model, "n_features_in_", len(features)) != len(features):
            raise TrainingContractError("Saved model feature count disagrees with manifest.")
        if fitted_names is not None and list(fitted_names) != features:
            raise TrainingContractError("Saved model feature order disagrees with manifest.")
    for model in models[1:3]:
        if list(model.classes_) != list(range(len(classes))):
            raise TrainingContractError("Saved model class columns disagree with manifest.")
    return models


def _numeric_features(features: pd.DataFrame) -> pd.DataFrame:
    values = features.apply(pd.to_numeric, errors="coerce")
    if (values.isna() & features.notna()).any().any():
        raise TrainingContractError("Prediction features contain nonnumeric values.")
    if np.isinf(values.to_numpy(dtype=float)).any():
        raise TrainingContractError("Prediction features contain infinite values.")
    return values


def _check_predictions(regression: np.ndarray, probabilities: np.ndarray, rows: int, classes: int) -> None:
    if (np.shape(regression) != (rows,) or np.shape(probabilities) != (rows, classes)
            or not np.isfinite(regression).all() or not np.isfinite(probabilities).all()):
        raise TrainingContractError("Model produced nonfinite predictions or an invalid output shape.")
    if ((probabilities < 0).any() or (probabilities > 1).any()
            or not np.allclose(probabilities.sum(axis=1), 1.0)):
        raise TrainingContractError("Model probabilities must be bounded and sum to one.")


def predict_run(directory: Path, features: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    regression, raw, calibrated, columns, classes = load_model_run(directory)
    if features.columns.tolist() != columns:
        raise TrainingContractError("Prediction features must match saved training order exactly.")
    values = _numeric_features(features)
    metadata = json.loads((directory / "training_config.json").read_text(encoding="utf-8"))
    with threadpool_limits(limits=metadata.get("runtime", {}).get("worker_threads", 8)):
        correction = metadata.get("prior_correction") or {}
        corrected = correction.get("recommended_probability_type") == "raw_prior_adjusted"
        predicted = regression.predict(values)
        probabilities = (raw if corrected else calibrated).predict_proba(values)
        if corrected:
            probabilities = _natural_prior_adjustment(
                probabilities,
                np.asarray([correction["calibration_prior"][name] for name in classes]),
                np.asarray([correction["training_prior"][name] for name in classes]),
            )
    _check_predictions(predicted, probabilities, len(values), len(classes))
    return predicted, probabilities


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
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
    psapi.GetProcessMemoryInfo.restype = ctypes.c_int
    success = psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb)
    return int(counters.peak_working_set_size) if success else None


@dataclass
class PreparedTraining:
    frame: pd.DataFrame
    predictors: list[str]
    identities: dict[str, Any]


def prepare_training(checkpoint: Path, config: ProjectConfig, split_file: Path | None = None,
                     *, require_classes: bool = True,
                     feature_extension: Path | None = None) -> PreparedTraining:
    validate_config(config)
    frame = load_checkpoint(checkpoint, config).sort_values(["game_id", "ply_number"]).reset_index(drop=True)
    groups = _load_predictors(checkpoint, frame)
    predictors, extra, enabled = select_predictors(
        groups, config.training_features, has_extension=feature_extension is not None,
    )
    checkpoint_metadata = json.loads((checkpoint / METADATA_NAME).read_text(encoding="utf-8"))
    history = None
    if enabled["use_history"]:
        settings = config.history
        if settings.use_all_features:
            settings = replace(settings, historical_fen_feature_groups=config.features.fen_feature_groups)
        history = HistoryPlan.build(settings, groups["fen"])
    extension_record = None
    if extra and feature_extension is not None:
        from chess_complexity.maia.extension import join_extension, load_extension

        additional = load_extension(feature_extension, frame, checkpoint_metadata)
        frame = join_extension(frame, additional)
        predictors.extend(extra)
        extension_record = {
            "path": str(feature_extension.resolve()),
            "seal_sha256": sha256_file(feature_extension / "completion.json"),
            "identity_sha256": sha256_file(feature_extension / "identity.json"),
            "settings": json.loads((feature_extension / "identity.json").read_text(encoding="utf-8"))["settings"],
            "dependency": json.loads((feature_extension / "dependency.json").read_text(encoding="utf-8")),
            "columns": EXTENSION_COLUMNS,
        }
    if predictors:
        frame[predictors] = _numeric_features(frame[predictors])
    frame = assign_splits(_target_frame(frame, config), config, split_file)
    selected = _apply_training_row_selector(frame, config)
    if history is not None:
        # Unselected positions are still valid context for later decisions in the same game.
        selected = history.attach(selected, frame)
        predictors.extend(history.columns)
    frame = selected
    if require_classes:
        _require_classes(frame, config)
    identities = {
        "checkpoint": {"path": str(checkpoint.resolve()),
                       "sha256": checkpoint_metadata["checkpoint_sha256"],
                       "extraction_fingerprint": checkpoint_metadata["extraction_fingerprint"]},
        "training_features": enabled,
        **({"history": asdict(history.settings)} if history is not None else {}),
        "feature_order": fingerprint({"columns": predictors}),
        "target": fingerprint(asdict(config.targets)),
        "training_row_selector": fingerprint({"column": _selector_column(config)}),
        "split": fingerprint({"games": frame[["game_id", SPLIT_COLUMN]].drop_duplicates()
                              .sort_values("game_id").to_dict("records")}),
        **({"feature_extension": extension_record} if extension_record is not None else {}),
    }
    return PreparedTraining(frame, predictors, identities)


def prepare_classification_strategy_training(
    checkpoint: Path, config: ProjectConfig, outer_split_file: Path,
    *, inner_counts: tuple[int, int, int] = INNER_SPLIT_COUNTS,
) -> tuple[PreparedTraining, pd.DataFrame]:
    """Create a deterministic, game-disjoint inner screen from outer training games only."""
    outer = prepare_training(checkpoint, config, outer_split_file, require_classes=False)
    if len(inner_counts) != 3 or any(not isinstance(count, int) or count <= 0 for count in inner_counts):
        raise TrainingContractError("Inner strategy split counts must be positive.")
    outer_games = outer.frame[["game_id", SPLIT_COLUMN]].drop_duplicates()
    train_games = sorted(outer_games.loc[outer_games[SPLIT_COLUMN] == "train", "game_id"])
    if len(train_games) != sum(inner_counts):
        raise TrainingContractError(
            f"Outer training partition has {len(train_games)} games; strategy screening requires {sum(inner_counts)}."
        )
    shuffled = np.random.default_rng(INNER_SPLIT_SEED).permutation(train_games)
    assignments = np.repeat(SPLITS, inner_counts)
    inner = pd.DataFrame({"game_id": shuffled, SPLIT_COLUMN: assignments})
    frame = outer.frame.loc[outer.frame[SPLIT_COLUMN] == "train"].drop(columns=SPLIT_COLUMN)
    frame = frame.merge(inner, on="game_id", how="left", validate="many_to_one")
    if frame[SPLIT_COLUMN].isna().any():
        raise TrainingContractError("Inner strategy split left a training row unassigned.")
    _require_classes(frame, config)
    identities = {
        **outer.identities,
        "outer_split": outer.identities["split"],
        "split": fingerprint({"games": inner.sort_values("game_id").to_dict("records")}),
        "strategy_screening": {
            "inner_seed": INNER_SPLIT_SEED,
            "inner_counts": dict(zip(SPLITS, inner_counts)),
            "outer_holdouts": ["calibration", "test"],
        },
    }
    return PreparedTraining(frame, outer.predictors, identities), outer_games


def calibrate_classifier(classifier: Any, features: pd.DataFrame, y: Any) -> Any:
    targets = np.asarray(y)
    if (targets.shape != (len(features),)
            or set(targets.tolist()) != set(classifier.classes_)):
        raise TrainingContractError("Calibration targets must cover the fitted classifier classes exactly.")
    # A frozen estimator never refits. One explicit partition predicts every
    # calibration row once, without imposing an irrelevant five-fold minimum.
    indices = np.arange(len(features))
    return CalibratedClassifierCV(
        FrozenEstimator(classifier), method="sigmoid", cv=[(indices, indices)], ensemble=False,
    ).fit(features, y)


def train_checkpoint(
    checkpoint: Path, config: ProjectConfig, *, split_file: Path | None = None,
    model_family: str | None = None, classification_strategy: str | None = None,
    _prepared: PreparedTraining | None = None,
    feature_extension: Path | None = None,
    progress: ProgressCallback | None = None,
    regression_parameters: dict[str, Any] | None = None,
    classification_parameters: dict[str, Any] | None = None,
    tuning_metadata: dict[str, Any] | None = None,
) -> Path:
    started = time.monotonic()
    if _prepared is not None and feature_extension is not None:
        raise TrainingContractError("Prepared training already fixes its feature set; do not add an extension again.")
    prepared = _prepared or prepare_training(
        checkpoint.resolve(), config, split_file, feature_extension=feature_extension,
    )
    with threadpool_limits(limits=config.runtime.worker_threads), warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        return _train_prepared(
            checkpoint, config, prepared, model_family, classification_strategy, started, captured, progress,
            regression_parameters, classification_parameters, tuning_metadata,
        )


def _train_prepared(
    checkpoint: Path, config: ProjectConfig, prepared: PreparedTraining,
    model_family: str | None, classification_strategy: str | None, started: float, all_warnings: list,
    progress: ProgressCallback | None = None,
    regression_parameters: dict[str, Any] | None = None,
    classification_parameters: dict[str, Any] | None = None,
    tuning_metadata: dict[str, Any] | None = None,
) -> Path:
    """Train and atomically save one run from previously validated data."""
    checkpoint = checkpoint.resolve()
    frame, predictors = prepared.frame, prepared.predictors
    names = [band.name for band in config.targets.bands]
    family = model_family or config.model.family
    strategy = classification_strategy or config.model.classification_strategy
    if family not in MODEL_FAMILIES:
        raise TrainingContractError(f"Unsupported baseline model family: {family}")
    if strategy not in CLASSIFICATION_STRATEGIES:
        raise TrainingContractError(f"Unsupported classification strategy: {strategy}")
    if strategy == "one-vs-rest" and family != "lightgbm":
        raise TrainingContractError("One-vs-rest is currently supported only for lightgbm.")
    root = config.paths.model_runs_dir
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%SZ")
    family_slug = family.replace("-", "_") + ("_one_vs_rest" if strategy == "one-vs-rest" else "")
    final = root / f"{stamp}__{family_slug}"
    suffix = 2
    while final.exists():
        final = root / f"{stamp}__{family_slug}_{suffix}"
        suffix += 1
    temporary = Path(tempfile.mkdtemp(prefix=".training-", dir=root))
    try:
        train = frame.loc[frame[SPLIT_COLUMN] == "train"]
        calibration = frame.loc[frame[SPLIT_COLUMN] == "calibration"]
        test = frame.loc[frame[SPLIT_COLUMN] == "test"]
        X_train, X_calibration, X_test = train[predictors], calibration[predictors], test[predictors]
        regressor, classifier, preset = build_estimators(
            family, config, regression_parameters=regression_parameters,
            classification_parameters=classification_parameters,
        )
        if strategy == "one-vs-rest":
            classifier = OneVsRestLightGBM(config, classes=len(names))
            preset = {**preset, "classification_strategy": strategy, "binary_objective": "binary"}
        timings: dict[str, float] = {}
        with threadpool_limits(limits=config.runtime.worker_threads):
            with warnings.catch_warnings(record=True) as captured:
                warnings.simplefilter("always")
                stage = time.monotonic()
                if progress:
                    progress({"phase": "regression_fit"})
                regressor.fit(X_train, train[LOG_TARGET_COLUMN])
                timings["regression_fit_seconds"] = time.monotonic() - stage
                stage = time.monotonic()
                if progress:
                    progress({"phase": "classification_fit"})
                if strategy == "one-vs-rest":
                    classifier.fit(X_train, train[CLASS_COLUMN], progress=progress)
                else:
                    classifier.fit(X_train, train[CLASS_COLUMN])
                timings["classification_fit_seconds"] = time.monotonic() - stage
            warning_messages = [str(item.message) for item in captured]
            stage = time.monotonic()
            if progress:
                progress({"phase": "calibration_fit"})
            calibrator = (
                OneVsRestCalibrator(classifier).fit(X_calibration, calibration[CLASS_COLUMN], progress=progress)
                if strategy == "one-vs-rest"
                else calibrate_classifier(classifier, X_calibration, calibration[CLASS_COLUMN])
            )
            timings["calibration_fit_seconds"] = time.monotonic() - stage
        stage = time.monotonic()
        if progress:
            progress({"phase": "evaluation"})
        regression_prediction = regressor.predict(X_test)
        raw_probability = classifier.predict_proba(X_test)
        calibrated_probability = calibrator.predict_proba(X_test)
        prior_correction = None
        if config.training_row_selector_column is not None:
            training_prior = np.bincount(train[CLASS_COLUMN], minlength=len(names)) / len(train)
            natural_prior = np.bincount(calibration[CLASS_COLUMN], minlength=len(names)) / len(calibration)
            if np.allclose(training_prior, np.full(len(names), 1 / len(names)), atol=1e-12):
                raw_prior_adjusted_probability = _natural_prior_adjustment(
                    raw_probability, natural_prior, training_prior,
                )
                calibrated_prior_adjusted_probability = _natural_prior_adjustment(
                    calibrated_probability, natural_prior, training_prior,
                )
                prior_correction = {
                    "recommended_probability_type": "raw_prior_adjusted",
                    "formula": "p(k|x) * calibration_prior(k) / training_prior(k), then normalize",
                    "training_prior": dict(zip(names, training_prior.tolist(), strict=True)),
                    "calibration_prior": dict(zip(names, natural_prior.tolist(), strict=True)),
                }
            else:
                raw_prior_adjusted_probability = raw_probability
                calibrated_prior_adjusted_probability = calibrated_probability
                prior_correction = {
                    "status": "not_applied",
                    "reason": "training rows are not exactly class-balanced",
                    "training_prior": dict(zip(names, training_prior.tolist(), strict=True)),
                }
        else:
            raw_prior_adjusted_probability = raw_probability
            calibrated_prior_adjusted_probability = calibrated_probability
        raw_independent = (
            classifier.predict_independent_proba(X_test) if strategy == "one-vs-rest" else None
        )
        calibrated_independent = (
            calibrator.predict_independent_proba(X_test) if strategy == "one-vs-rest" else None
        )
        for estimator, probability in ((classifier, raw_probability), (calibrator, calibrated_probability)):
            if list(estimator.classes_) != list(range(len(names))):
                raise TrainingContractError("Estimator probability class order is invalid.")
            _check_predictions(regression_prediction, probability, len(X_test), len(names))
        regression_metrics = _metrics(
            test[LOG_TARGET_COLUMN].to_numpy(),
            test["raw_cpl"].to_numpy(),
            regression_prediction,
            config.targets.regression_cpl_cap_pawns,
        )
        raw_metrics, raw_band_metrics = _classification_metrics(test[CLASS_COLUMN].to_numpy(), raw_probability, names)
        calibrated_metrics, calibrated_band_metrics = _classification_metrics(test[CLASS_COLUMN].to_numpy(), calibrated_probability, names)
        raw_prior_adjusted_metrics, raw_prior_adjusted_band_metrics = _classification_metrics(
            test[CLASS_COLUMN].to_numpy(), raw_prior_adjusted_probability, names,
        )
        calibrated_prior_adjusted_metrics, calibrated_prior_adjusted_band_metrics = _classification_metrics(
            test[CLASS_COLUMN].to_numpy(), calibrated_prior_adjusted_probability, names,
        )
        independent_band_metrics: dict[str, pd.DataFrame] = {}
        if raw_independent is not None and calibrated_independent is not None:
            independent_band_metrics = {
                "raw": _band_metrics(test[CLASS_COLUMN].to_numpy(), raw_independent, names),
                "calibrated": _band_metrics(test[CLASS_COLUMN].to_numpy(), calibrated_independent, names),
            }
        calibration_data = pd.concat([
            _calibration_data(test[CLASS_COLUMN].to_numpy(), raw_probability, names, "raw"),
            _calibration_data(test[CLASS_COLUMN].to_numpy(), calibrated_probability, names, "calibrated"),
            _calibration_data(test[CLASS_COLUMN].to_numpy(), raw_prior_adjusted_probability, names, "raw_prior_adjusted"),
            _calibration_data(test[CLASS_COLUMN].to_numpy(), calibrated_prior_adjusted_probability, names, "calibrated_prior_adjusted"),
        ], ignore_index=True)
        timings["evaluation_seconds"] = time.monotonic() - stage
        pd.DataFrame({"column": predictors}).to_csv(temporary / "feature_columns.csv", index=False)
        frame[["game_id", SPLIT_COLUMN]].drop_duplicates().sort_values("game_id").to_csv(temporary / "split_game_ids.csv", index=False)
        _write_json(temporary / "class_order.json", names)
        stage = time.monotonic()
        if progress:
            progress({"phase": "serialization"})
        joblib.dump(regressor, temporary / "regression_model.joblib")
        joblib.dump(classifier, temporary / "classification_raw_model.joblib")
        joblib.dump(calibrator, temporary / "classification_calibrated_model.joblib")
        timings["serialization_seconds"] = time.monotonic() - stage
        _write_json(temporary / "regression_metrics.json", regression_metrics)
        _write_json(temporary / "classification_metrics.json", {
            "raw": raw_metrics, "calibrated": calibrated_metrics,
            "raw_prior_adjusted": raw_prior_adjusted_metrics,
            "calibrated_prior_adjusted": calibrated_prior_adjusted_metrics,
        })
        raw_band_metrics.assign(probability_type="raw").to_csv(temporary / "classification_band_metrics.csv", index=False)
        calibrated_band_metrics.assign(probability_type="calibrated").to_csv(temporary / "classification_band_metrics_calibrated.csv", index=False)
        pd.concat([
            raw_prior_adjusted_band_metrics.assign(probability_type="raw_prior_adjusted"),
            calibrated_prior_adjusted_band_metrics.assign(probability_type="calibrated_prior_adjusted"),
        ], ignore_index=True).to_csv(temporary / "classification_band_metrics_prior_adjusted.csv", index=False)
        for kind, metrics in independent_band_metrics.items():
            metrics.assign(probability_type=f"{kind}_independent").to_csv(
                temporary / f"classification_band_metrics_{kind}_independent.csv", index=False,
            )
        calibration_data.to_csv(temporary / "calibration_curve_test.csv", index=False)
        _plot_calibration(calibration_data, temporary / "calibration_curve_test.png")
        predictions = test[["game_id", "ply_number", "raw_cpl", LOG_TARGET_COLUMN, CLASS_COLUMN]].copy()
        predictions["predicted_log_cpl"] = regression_prediction
        predictions["predicted_capped_cpl"] = np.expm1(np.clip(
            regression_prediction, 0, np.log1p(config.targets.regression_cpl_cap_pawns)))
        for index, name in enumerate(names):
            predictions[f"raw_probability_{name}"] = raw_probability[:, index]
            predictions[f"calibrated_probability_{name}"] = calibrated_probability[:, index]
            predictions[f"raw_prior_adjusted_probability_{name}"] = raw_prior_adjusted_probability[:, index]
            predictions[f"calibrated_prior_adjusted_probability_{name}"] = calibrated_prior_adjusted_probability[:, index]
            if raw_independent is not None and calibrated_independent is not None:
                predictions[f"raw_independent_probability_{name}"] = raw_independent[:, index]
                predictions[f"calibrated_independent_probability_{name}"] = calibrated_independent[:, index]
        predictions.to_csv(temporary / "held_out_predictions.csv", index=False)
        split_counts = {split: {"games": int(frame.loc[frame[SPLIT_COLUMN] == split, "game_id"].nunique()), "rows": int((frame[SPLIT_COLUMN] == split).sum()), "class_counts": frame.loc[frame[SPLIT_COLUMN] == split, CLASS_COLUMN].value_counts().sort_index().to_dict()} for split in SPLITS}
        from importlib.metadata import version
        libraries = ("scikit-learn", "numpy", "pandas", "joblib", "threadpoolctl")
        if family in {"lightgbm", "catboost", "xgboost"}:
            libraries += (family,)
        metadata = {
            "run_version": RUN_VERSION, "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "model_family": family, "classification_strategy": strategy,
            "probability_semantics": (
                "five mutually exclusive multiclass probabilities; use raw_prior_adjusted for balanced training"
                if strategy == "multiclass" and (prior_correction or {}).get("recommended_probability_type") == "raw_prior_adjusted"
                else "five mutually exclusive multiclass probabilities" if strategy == "multiclass"
                else "five independent binary scores plus row-normalized five-column common-interface probabilities"
            ),
            "checkpoint": prepared.identities["checkpoint"],
            "identities": prepared.identities,
            "feature_count": len(predictors), "class_order": names, "target": {"regression_cpl_cap_pawns": config.targets.regression_cpl_cap_pawns, "bands": [asdict(band) for band in config.targets.bands]},
            "split": (
                {"train_games": split_counts["train"]["games"],
                 "calibration_games": split_counts["calibration"]["games"],
                 "test_games": split_counts["test"]["games"],
                 "random_seed": (
                     prepared.identities["strategy_screening"]["inner_seed"]
                     if prepared.identities.get("strategy_screening")
                     else prepared.identities["t05"]["fold_seed"]
                 )}
                if prepared.identities.get("strategy_screening") or prepared.identities.get("t05") else asdict(config.split)
            ),
            "evaluation_partition": (
                "inner_validation" if prepared.identities.get("strategy_screening") or prepared.identities.get("t05")
                else "outer_test"
            ),
            "strategy_screening": prepared.identities.get("strategy_screening"),
            "runtime": {"worker_threads": config.runtime.worker_threads, "device": config.runtime.device},
            "preset": preset, "regression_parameters": _resolved_parameters(regressor),
            "classification_parameters": _resolved_parameters(classifier),
            "tuning_enabled": bool(tuning_metadata and tuning_metadata.get("mode") not in {
                "reused_fixed_parameters",
            }),
            "tuning": tuning_metadata,
            "prior_correction": prior_correction,
            "sklearn_version": sklearn.__version__, "python": platform.python_version(), "split_counts": split_counts,
            "library_versions": {name: version(name) for name in libraries},
            "timings": timings,
            "feature_row_prediction_latency": _latency_ms(regressor, calibrator, X_test.iloc[[0]]),
            "model_size_bytes": {name: (temporary / name).stat().st_size for name in ("regression_model.joblib", "classification_raw_model.joblib", "classification_calibrated_model.joblib")},
            "warnings": list(dict.fromkeys(warning_messages + [str(w.message) for w in all_warnings])),
        }
        _write_json(temporary / "training_config.json", metadata)
        joblib.dump(X_test.iloc[:10], temporary / "reload_features.joblib")
        _write_json(temporary / "reload_expected.json", {
            "regression": regression_prediction[:10].tolist(),
            "probabilities": calibrated_probability[:10].tolist(),
            "raw_probabilities": raw_probability[:10].tolist(),
            **({"raw_independent": raw_independent[:10].tolist(),
                "calibrated_independent": calibrated_independent[:10].tolist()}
               if raw_independent is not None else {}),
        })
        _write_json(temporary / "completion.json", {"status": "complete"})
        _write_json(temporary / "artifact_manifest.json", _artifact_manifest(temporary))
        stage = time.monotonic()
        if progress:
            progress({"phase": "verification"})
        verification = subprocess.run(
            [sys.executable, "-m", "chess_complexity.modeling.verify_run", str(temporary)],
            check=True, capture_output=True, text=True,
        )
        metadata["fresh_process_reload"] = json.loads(verification.stdout)
        timings["verification_seconds"] = time.monotonic() - stage
        metadata["peak_process_working_set_bytes"] = _peak_memory_bytes()
        metadata["peak_memory_unavailable_reason"] = (
            None if metadata["peak_process_working_set_bytes"] is not None
            else "OS peak working-set measurement is unavailable on this platform or the OS call failed."
        )
        metadata["elapsed_seconds"] = time.monotonic() - started
        metadata["elapsed_scope"] = "preparation through reload verification; excludes final metadata seal and rename"
        _write_json(temporary / "training_config.json", metadata)
        _write_json(temporary / "artifact_manifest.json", _artifact_manifest(temporary))
        temporary.replace(final)
    except Exception as exc:
        _write_json(temporary / "completion.json", {"status": "failed", "error": f"{type(exc).__name__}: {exc}"})
        failed = root / f"{stamp}_{uuid.uuid4().hex[:8]}__{family_slug}_failed"
        temporary.replace(failed)
        raise
    return final


def _baseline_worker(
    checkpoint: Path, config: ProjectConfig, prepared_file: Path, family: str, result: Any
) -> None:
    """Run one baseline in an isolated process so its peak memory is attributable."""
    try:
        from chess_complexity.run_jobs import own_child_processes
        _job_handle = own_child_processes()  # Reap the reload subprocess on deadline termination.
        result.put({"status": "complete", "run": str(train_checkpoint(
            checkpoint, config, model_family=family, classification_strategy="multiclass",
            _prepared=joblib.load(prepared_file),
        )), "peak_process_working_set_bytes": _peak_memory_bytes()})
    except Exception as exc:  # noqa: BLE001 - return third-party errors to the suite report.
        result.put({"status": "failed", "reason": f"{type(exc).__name__}: {exc}"})


def _prepare_worker(checkpoint: Path, config: ProjectConfig, split_file: Path | None,
                    suite: Path, result: Any) -> None:
    try:
        prepared = prepare_training(checkpoint, config, split_file)
        prepared.frame[["game_id", SPLIT_COLUMN]].drop_duplicates().sort_values("game_id").to_csv(
            suite / "split_game_ids.csv", index=False,
        )
        joblib.dump(prepared, suite / "prepared.joblib")
        result.put({"status": "complete", "identities": prepared.identities})
    except Exception as exc:  # noqa: BLE001 - isolated stage failures belong in the report.
        result.put({"status": "failed", "reason": f"{type(exc).__name__}: {exc}"})


def _run_worker(target: Any, args: tuple, deadline: float,
                progress: ProgressCallback | None = None) -> dict[str, Any]:
    if time.monotonic() >= deadline:
        return {"status": "unstarted", "reason": "suite time budget exhausted"}
    context = multiprocessing.get_context("spawn")
    result = context.Queue()
    worker = context.Process(target=target, args=(*args, result))
    started = time.monotonic()
    try:
        worker.start()
        outcome = None
        # Drain while the process is alive: joining first deadlocks when its
        # Queue feeder cannot flush a result larger than the pipe buffer.
        while time.monotonic() < deadline:
            try:
                message = result.get(timeout=min(0.1, max(0, deadline - time.monotonic())))
            except queue.Empty:
                if not worker.is_alive():
                    break
                continue
            if "progress" in message:
                if progress:
                    progress(message["progress"])
            else:
                outcome = message
                break
        worker.join(max(0, deadline - time.monotonic()))
        if worker.is_alive():
            worker.terminate()
            worker.join(5)
            if worker.is_alive():
                worker.kill()
                worker.join(5)
            return {"status": "timed_out", "reason": "suite time budget exhausted"}
        if worker.exitcode != 0:
            return {"status": "failed", "reason": f"Worker exited with code {worker.exitcode}"}
        if outcome is None:
            raise TrainingContractError("Worker exited without a result.")
        outcome["worker_elapsed_seconds"] = time.monotonic() - started
        return outcome
    except Exception as exc:  # noqa: BLE001 - include spawn/queue/native worker failures.
        return {"status": "failed", "reason": f"{type(exc).__name__}: {exc}"}
    finally:
        result.close()
        if worker.pid is not None and worker.is_alive():
            worker.kill()
            worker.join(5)
        worker.close()


def benchmark_baselines(
    checkpoint: Path, config: ProjectConfig, *, split_file: Path | None = None,
    families: tuple[str, ...] = MODEL_FAMILIES, time_budget_minutes: float = 15.0,
    progress: ProgressCallback | None = None,
) -> tuple[Path, bool]:
    """Run sequential fixed baselines and write a descriptive, reproducible comparison."""
    started = time.monotonic()
    if not math.isfinite(time_budget_minutes) or time_budget_minutes <= 0:
        raise TrainingContractError("time budget must be positive.")
    selected = tuple(dict.fromkeys(families))
    unknown = sorted(set(selected) - set(MODEL_FAMILIES))
    if not selected or unknown:
        raise TrainingContractError("Baseline models must be nonempty supported family names.")
    validate_config(config)
    deadline = started + time_budget_minutes * 60
    from chess_complexity.run_jobs import resources
    environment = resources(config.paths.project_root)
    environment["worker_threads"] = config.runtime.worker_threads
    root = config.paths.results_dir / "comparisons"
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%SZ")
    suite = root / f"{stamp}_{uuid.uuid4().hex[:8]}__cpu_baselines"
    suite.mkdir()
    preparation = _run_worker(_prepare_worker, (checkpoint.resolve(), config, split_file, suite), deadline)
    identities = preparation.get("identities")
    records: list[dict[str, Any]] = []
    band_records: list[dict[str, Any]] = []
    completed: list[str] = []
    curve_records: list[dict[str, Any]] = []
    status = "complete"
    for family in selected:
        if progress:
            progress({"phase": "benchmark_family", "family": family,
                      "completed_families": len(completed), "total_families": len(selected),
                      "comparison": str(suite)})
        if preparation["status"] != "complete":
            records.append({"model_family": family, "status": "unstarted",
                            "reason": "Preparation did not complete: " + preparation.get("reason", "unknown")})
            status = "incomplete"
            continue
        outcome = _run_worker(_baseline_worker,
                              (checkpoint, config, suite / "prepared.joblib", family), deadline)
        try:
            if outcome["status"] != "complete":
                records.append({"model_family": family, **outcome})
                status = "incomplete"
                continue
            run = Path(outcome["run"])
            metadata = json.loads((run / "training_config.json").read_text(encoding="utf-8"))
            if metadata["identities"] != identities:
                raise TrainingContractError("Family checkpoint, split, feature or target identities differ.")
            classification = json.loads((run / "classification_metrics.json").read_text(encoding="utf-8"))
            regression = json.loads((run / "regression_metrics.json").read_text(encoding="utf-8"))
            record = {
                "model_family": family, "status": "complete", "model_run": str(run),
                "elapsed_seconds": outcome["worker_elapsed_seconds"], **regression,
                "peak_process_working_set_bytes": outcome["peak_process_working_set_bytes"],
                **metadata["timings"], **metadata["feature_row_prediction_latency"],
                "warnings": " | ".join(metadata["warnings"]),
                "feature_order_identity": identities["feature_order"],
                "split_identity": identities["split"], "target_identity": identities["target"],
                "checkpoint_identity": identities["checkpoint"]["sha256"],
                "raw_log_loss": classification["raw"]["log_loss"],
                "raw_accuracy": classification["raw"]["accuracy"],
                "raw_macro_f1": classification["raw"]["macro_f1"],
                "calibrated_log_loss": classification["calibrated"]["log_loss"],
                "calibrated_accuracy": classification["calibrated"]["accuracy"],
                "calibrated_macro_f1": classification["calibrated"]["macro_f1"],
                "model_size_bytes": sum(metadata["model_size_bytes"].values()),
                "prediction_median_ms": metadata["feature_row_prediction_latency"]["classification_median_ms"],
                "prediction_p95_ms": metadata["feature_row_prediction_latency"]["classification_p95_ms"],
            }
            run_bands = []
            for filename in ("classification_band_metrics.csv", "classification_band_metrics_calibrated.csv"):
                bands = pd.read_csv(run / filename)
                run_bands.extend(bands.assign(model_family=family).to_dict("records"))
            curves = pd.read_csv(run / "calibration_curve_test.csv")
            records.append(record)
            band_records.extend(run_bands)
            curve_records.extend(curves.assign(model_family=family).to_dict("records"))
            completed.append(family)
        except Exception as exc:  # noqa: BLE001 - malformed artifacts fail only their family.
            records.append({"model_family": family, "status": "failed", "reason": f"{type(exc).__name__}: {exc}"})
            status = "incomplete"
        finally:
            pd.DataFrame(records).to_csv(suite / "baseline_comparison.csv", index=False)
    comparison = pd.DataFrame(records)
    comparison.to_csv(suite / "baseline_comparison.csv", index=False)
    pd.DataFrame(band_records).to_csv(suite / "baseline_band_comparison.csv", index=False)
    pd.DataFrame(curve_records).to_csv(suite / "baseline_calibration_curves.csv", index=False)
    (suite / "baseline_band_comparison.md").write_text(_markdown_table(pd.DataFrame(band_records)), encoding="utf-8")
    lines = ["# CPU baseline comparison", "", "Descriptive evidence only; it does not select a winning model.", "", _markdown_table(comparison)]
    (suite / "baseline_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    _write_json(suite / "suite_metadata.json", {
        "status": status, "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "checkpoint": str(checkpoint.resolve()), "split_file": str(suite / "split_game_ids.csv"),
        "identities": identities, "preparation": preparation,
        "families": list(selected), "completed_families": completed, "time_budget_minutes": time_budget_minutes,
        "elapsed_seconds": time.monotonic() - started,
        "environment": environment,
    })
    return suite, status == "complete"


def _strategy_prepare_worker(
    checkpoint: Path, config: ProjectConfig, outer_split_file: Path, suite: Path, result: Any,
) -> None:
    try:
        prepared, outer_games = prepare_classification_strategy_training(
            checkpoint, config, outer_split_file,
        )
        outer_games.sort_values("game_id").to_csv(suite / "outer_split_game_ids.csv", index=False)
        prepared.frame[["game_id", SPLIT_COLUMN]].drop_duplicates().sort_values("game_id").to_csv(
            suite / "inner_split_game_ids.csv", index=False,
        )
        joblib.dump(prepared, suite / "prepared.joblib")
        result.put({"status": "complete", "identities": prepared.identities})
    except Exception as exc:  # noqa: BLE001 - report preparation errors in the suite artifact.
        result.put({"status": "failed", "reason": f"{type(exc).__name__}: {exc}"})


def _strategy_worker(
    checkpoint: Path, config: ProjectConfig, prepared_file: Path, strategy: str, result: Any,
) -> None:
    try:
        from chess_complexity.run_jobs import own_child_processes
        _job_handle = own_child_processes()
        result.put({
            "status": "complete",
            "run": str(train_checkpoint(
                checkpoint, config, model_family="lightgbm", classification_strategy=strategy,
                _prepared=joblib.load(prepared_file),
                progress=lambda event: result.put({"progress": {**event, "strategy": strategy}}),
            )),
            "peak_process_working_set_bytes": _peak_memory_bytes(),
        })
    except Exception as exc:  # noqa: BLE001 - preserve a failed strategy without hiding it.
        result.put({"status": "failed", "reason": f"{type(exc).__name__}: {exc}"})


def benchmark_classification_strategies(
    checkpoint: Path, config: ProjectConfig, *, outer_split_file: Path,
    time_budget_minutes: float = 15.0, preparation_budget_minutes: float = 5.0,
    progress: ProgressCallback | None = None,
) -> tuple[Path, bool]:
    """Compare LightGBM multiclass and one-vs-rest on a shared inner validation split."""
    if (not math.isfinite(time_budget_minutes) or time_budget_minutes <= 0
            or not math.isfinite(preparation_budget_minutes) or preparation_budget_minutes <= 0):
        raise TrainingContractError("Strategy time budgets must be positive and finite.")
    validate_config(config)
    from chess_complexity.run_jobs import resources
    environment = {**resources(config.paths.project_root), "worker_threads": config.runtime.worker_threads}
    root = config.paths.results_dir / "comparisons"
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%SZ")
    suite = root / f"{stamp}_{uuid.uuid4().hex[:8]}__lightgbm_classification_strategies"
    suite.mkdir()
    preparation = _run_worker(
        _strategy_prepare_worker,
        (checkpoint.resolve(), config, outer_split_file.resolve(), suite),
        time.monotonic() + preparation_budget_minutes * 60,
    )
    identities = preparation.get("identities")
    records: list[dict[str, Any]] = []
    bands: list[dict[str, Any]] = []
    independent_bands: list[dict[str, Any]] = []
    curves: list[dict[str, Any]] = []
    completed: list[str] = []
    status = "complete"
    for strategy in CLASSIFICATION_STRATEGIES:
        if progress:
            progress({
                "phase": "benchmark_classification_strategy", "strategy": strategy,
                "completed_strategies": len(completed), "total_strategies": len(CLASSIFICATION_STRATEGIES),
                "comparison": str(suite),
            })
        if preparation["status"] != "complete":
            records.append({"classification_strategy": strategy, "status": "unstarted",
                            "reason": "Preparation did not complete: " + preparation.get("reason", "unknown")})
            status = "incomplete"
            continue
        outcome = _run_worker(
            _strategy_worker, (checkpoint, config, suite / "prepared.joblib", strategy),
            time.monotonic() + time_budget_minutes * 60,
            progress=progress,
        )
        try:
            if outcome["status"] != "complete":
                records.append({"classification_strategy": strategy, **outcome})
                status = "incomplete"
                continue
            run = Path(outcome["run"])
            metadata = json.loads((run / "training_config.json").read_text(encoding="utf-8"))
            if metadata["identities"] != identities:
                raise TrainingContractError("Strategy checkpoint, feature, target, or inner split identities differ.")
            metrics = json.loads((run / "classification_metrics.json").read_text(encoding="utf-8"))
            record = {
                "classification_strategy": strategy, "status": "complete", "model_run": str(run),
                "elapsed_seconds": outcome["worker_elapsed_seconds"],
                "peak_process_working_set_bytes": outcome["peak_process_working_set_bytes"],
                **metadata["timings"], **metadata["feature_row_prediction_latency"],
                "raw_log_loss": metrics["raw"]["log_loss"],
                "raw_accuracy": metrics["raw"]["accuracy"], "raw_macro_f1": metrics["raw"]["macro_f1"],
                "calibrated_log_loss": metrics["calibrated"]["log_loss"],
                "calibrated_accuracy": metrics["calibrated"]["accuracy"],
                "calibrated_macro_f1": metrics["calibrated"]["macro_f1"],
                "model_size_bytes": sum(metadata["model_size_bytes"].values()),
                "warnings": " | ".join(metadata["warnings"]),
                "checkpoint_identity": identities["checkpoint"]["sha256"],
                "outer_split_identity": identities["outer_split"],
                "inner_split_identity": identities["split"],
                "feature_order_identity": identities["feature_order"], "target_identity": identities["target"],
                "peak_memory_unavailable_reason": metadata.get("peak_memory_unavailable_reason"),
            }
            run_bands, run_independent_bands = [], []
            for filename in ("classification_band_metrics.csv", "classification_band_metrics_calibrated.csv"):
                run_bands.extend(pd.read_csv(run / filename).assign(classification_strategy=strategy).to_dict("records"))
            for kind in ("raw", "calibrated"):
                path = run / f"classification_band_metrics_{kind}_independent.csv"
                if strategy == "one-vs-rest":
                    run_independent_bands.extend(pd.read_csv(path).assign(classification_strategy=strategy).to_dict("records"))
            run_curves = pd.read_csv(run / "calibration_curve_test.csv").assign(classification_strategy=strategy).to_dict("records")
            records.append(record)
            bands.extend(run_bands)
            independent_bands.extend(run_independent_bands)
            curves.extend(run_curves)
            completed.append(strategy)
        except Exception as exc:  # noqa: BLE001 - malformed completed artifacts become failed evidence.
            records.append({"classification_strategy": strategy, "status": "failed", "reason": f"{type(exc).__name__}: {exc}"})
            status = "incomplete"
        finally:
            pd.DataFrame(records).to_csv(suite / "classification_strategy_comparison.csv", index=False)
    comparison = pd.DataFrame(records)
    comparison.to_csv(suite / "classification_strategy_comparison.csv", index=False)
    pd.DataFrame(bands).to_csv(suite / "classification_strategy_band_comparison.csv", index=False)
    pd.DataFrame(independent_bands).to_csv(suite / "classification_strategy_independent_band_comparison.csv", index=False)
    pd.DataFrame(curves).to_csv(suite / "classification_strategy_calibration_curves.csv", index=False)
    (suite / "classification_strategy_comparison.md").write_text(
        "# LightGBM classification strategy comparison\n\n"
        "Descriptive inner-validation evidence only; outer calibration and test games were not used.\n\n"
        + _markdown_table(comparison) + "\n", encoding="utf-8",
    )
    _write_json(suite / "suite_metadata.json", {
        "status": status, "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "checkpoint": str(checkpoint.resolve()), "outer_split_file": str(outer_split_file.resolve()),
        "inner_split_file": str(suite / "inner_split_game_ids.csv"), "identities": identities,
        "preparation": preparation, "strategies": list(CLASSIFICATION_STRATEGIES),
        "completed_strategies": completed, "time_budget_minutes_per_strategy": time_budget_minutes,
        "preparation_budget_minutes": preparation_budget_minutes,
        "environment": environment,
    })
    return suite, status == "complete"

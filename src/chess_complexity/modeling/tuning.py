"""Leakage-safe, budgeted FLAML CFO tuning for the T-05 LightGBM screen."""

from __future__ import annotations

import json
import math
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from flaml import CFO, tune
from flaml.tune.searcher import RandomSearch
from sklearn.metrics import log_loss

from chess_complexity.config import ProjectConfig, validate_config
from chess_complexity.modeling.training import (
    CLASS_COLUMN,
    LOG_TARGET_COLUMN,
    SPLIT_COLUMN,
    PreparedTraining,
    TrainingContractError,
    _check_predictions,
    _markdown_table,
    _peak_memory_bytes,
    _run_worker,
    build_estimators,
    fingerprint,
    prepare_training,
    train_checkpoint,
)
from chess_complexity.progress import ProgressCallback

TUNING_FOLD_SEED = 45
TUNING_FOLDS = 3
INNER_COUNTS = {"train": 15_955, "calibration": 2_000, "test": 2_000}
SEARCH_SPACE = {
    "n_estimators": tune.lograndint(50, 1001),
    "learning_rate": tune.loguniform(0.01, 0.2),
    "num_leaves": tune.lograndint(7, 128),
    "min_child_samples": tune.lograndint(10, 201),
    "colsample_bytree": tune.uniform(0.6, 1.0),
    "reg_alpha": tune.uniform(0.0, 10.0),
    "reg_lambda": tune.uniform(0.0, 10.0),
}
FIXED_PARAMETERS = {
    "n_estimators": 100,
    "learning_rate": 0.1,
    "num_leaves": 31,
    "min_child_samples": 20,
    "colsample_bytree": 1.0,
    "reg_alpha": 0.0,
    "reg_lambda": 0.0,
}
SEARCH_METHODS = ("cfo", "random")
MAX_STALLED_PROPOSALS = 100


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")


def _validated_inner_split(outer: PreparedTraining, inner_file: Path) -> pd.DataFrame:
    if not inner_file.is_file():
        raise TrainingContractError("T-05 requires the saved T-04b inner split file.")
    inner = pd.read_csv(inner_file)
    if list(inner.columns) != ["game_id", SPLIT_COLUMN] or inner["game_id"].duplicated().any():
        raise TrainingContractError("Inner split must contain each game_id once with its partition.")
    outer_games = outer.frame[["game_id", SPLIT_COLUMN]].drop_duplicates()
    allowed = set(outer_games.loc[outer_games[SPLIT_COLUMN] == "train", "game_id"])
    if set(inner["game_id"]) != allowed:
        raise TrainingContractError("Inner split must cover exactly the outer training games.")
    if inner[SPLIT_COLUMN].value_counts().to_dict() != INNER_COUNTS:
        raise TrainingContractError("Inner split counts must be 15955 training, 2000 calibration, and 2000 validation games.")
    return inner


def prepare_t05_training(checkpoint: Path, config: ProjectConfig, outer_split_file: Path,
                         inner_split_file: Path) -> tuple[PreparedTraining, pd.DataFrame]:
    """Prepare only T-04a outer-training games with the immutable T-04b inner split."""
    outer = prepare_training(checkpoint, config, outer_split_file, require_classes=False)
    inner = _validated_inner_split(outer, inner_split_file)
    frame = outer.frame.loc[outer.frame[SPLIT_COLUMN] == "train"].drop(columns=SPLIT_COLUMN)
    frame = frame.merge(inner, on="game_id", how="left", validate="many_to_one")
    if frame[SPLIT_COLUMN].isna().any():
        raise TrainingContractError("Inner split left training rows unassigned.")
    identities = {
        **outer.identities,
        "outer_split": outer.identities["split"],
        "split": fingerprint({"games": inner.sort_values("game_id").to_dict("records")}),
        "t05": {"inner_split_file": str(inner_split_file.resolve()), "fold_seed": TUNING_FOLD_SEED,
                 "folds": TUNING_FOLDS, "outer_holdouts": ["calibration", "test"]},
    }
    return PreparedTraining(frame, outer.predictors, identities), inner


def assign_tuning_folds(prepared: PreparedTraining) -> pd.DataFrame:
    games = sorted(pd.unique(prepared.frame.loc[prepared.frame[SPLIT_COLUMN] == "train", "game_id"]), key=str)
    if len(games) < TUNING_FOLDS:
        raise TrainingContractError("T-05 requires at least three inner training games.")
    shuffled = np.random.default_rng(TUNING_FOLD_SEED).permutation(games)
    folds = np.empty(len(shuffled), dtype=int)
    for index, group in enumerate(np.array_split(np.arange(len(shuffled)), TUNING_FOLDS)):
        folds[group] = index
    assignment = pd.DataFrame({"game_id": shuffled, "fold": folds})
    counts = assignment["fold"].value_counts()
    if set(counts.index) != set(range(TUNING_FOLDS)) or counts.max() - counts.min() > 1:
        raise TrainingContractError("Tuning fold assignment is unbalanced.")
    return assignment.sort_values("game_id").reset_index(drop=True)


def validate_tuning_folds(prepared: PreparedTraining, folds_file: Path) -> pd.DataFrame:
    """Load the immutable T-05 fold assignment and reject drift or holdout games."""
    if not folds_file.is_file():
        raise TrainingContractError("Tuning-method benchmark requires a saved T-05 fold assignment.")
    assignment = pd.read_csv(folds_file)
    if list(assignment.columns) != ["game_id", "fold"] or assignment["game_id"].duplicated().any():
        raise TrainingContractError("Tuning folds must contain each game_id once with its fold.")
    expected = assign_tuning_folds(prepared)
    actual = assignment.sort_values("game_id").reset_index(drop=True)
    if not actual.equals(expected):
        raise TrainingContractError("Saved T-05 tuning folds are incompatible with the immutable seed-45 assignment.")
    return actual


def _canonical_parameters(parameters: dict[str, Any]) -> dict[str, Any]:
    """Give numerically equivalent proposals one durable identity before fitting."""
    canonical: dict[str, Any] = {}
    for key, value in parameters.items():
        if isinstance(value, np.generic):
            value = value.item()
        canonical[key] = float(f"{value:.12g}") if isinstance(value, float) else value
    return canonical


def _parameter_key(parameters: dict[str, Any]) -> str:
    return json.dumps(_canonical_parameters(parameters), sort_keys=True, separators=(",", ":"))


def _trial_worker(prepared_file: Path, folds_file: Path, config: ProjectConfig, objective: str,
                  parameters: dict[str, Any], result: Any) -> None:
    """Fit all folds sequentially; only a fully pooled score is eligible."""
    try:
        prepared: PreparedTraining = joblib.load(prepared_file)
        folds = pd.read_csv(folds_file)
        frame = prepared.frame.merge(folds, on="game_id", how="left", validate="many_to_one")
        if frame.loc[frame[SPLIT_COLUMN] == "train", "fold"].isna().any():
            raise TrainingContractError("Tuning fold assignment left a training row unassigned.")
        train_rows = frame.loc[frame[SPLIT_COLUMN] == "train"]
        predictors = prepared.predictors
        squared_errors: list[np.ndarray] = []
        targets: list[np.ndarray] = []
        probabilities: list[np.ndarray] = []
        folds_completed: list[int] = []
        for fold in range(TUNING_FOLDS):
            result.put({"progress": {"phase": "tuning_fold", "objective": objective, "fold": fold}})
            fit = train_rows.loc[train_rows["fold"] != fold]
            validate = train_rows.loc[train_rows["fold"] == fold]
            if fit["game_id"].isin(validate["game_id"]).any():
                raise TrainingContractError("A game crosses tuning folds.")
            regression, classifier, _ = build_estimators(
                "lightgbm", config,
                regression_parameters=parameters if objective == "regression" else None,
                classification_parameters=parameters if objective == "classification" else None,
            )
            if objective == "regression":
                regression.fit(fit[predictors], fit[LOG_TARGET_COLUMN])
                prediction = regression.predict(validate[predictors])
                if not np.isfinite(prediction).all():
                    raise TrainingContractError("Regression trial produced nonfinite predictions.")
                squared_errors.append((prediction - validate[LOG_TARGET_COLUMN].to_numpy()) ** 2)
            else:
                classifier.fit(fit[predictors], fit[CLASS_COLUMN])
                prediction = classifier.predict_proba(validate[predictors])
                _check_predictions(np.zeros(len(validate)), prediction, len(validate), 5)
                targets.append(validate[CLASS_COLUMN].to_numpy())
                probabilities.append(prediction)
            folds_completed.append(fold)
        if objective == "regression":
            value = float(math.sqrt(np.mean(np.concatenate(squared_errors))))
        else:
            value = float(log_loss(np.concatenate(targets), np.vstack(probabilities), labels=list(range(5))))
        result.put({"status": "complete", "objective": value, "folds_completed": folds_completed,
                    "parameters": parameters, "peak_process_working_set_bytes": _peak_memory_bytes()})
    except Exception as exc:  # noqa: BLE001
        result.put({"status": "failed", "reason": f"{type(exc).__name__}: {exc}"})


def _prepare_worker(checkpoint: Path, config: ProjectConfig, outer_split_file: Path, inner_split_file: Path,
                    suite: Path, result: Any) -> None:
    try:
        prepared, inner = prepare_t05_training(checkpoint, config, outer_split_file, inner_split_file)
        folds = assign_tuning_folds(prepared)
        joblib.dump(prepared, suite / "prepared.joblib")
        inner.sort_values("game_id").to_csv(suite / "inner_split_game_ids.csv", index=False)
        folds.to_csv(suite / "tuning_fold_game_ids.csv", index=False)
        result.put({"status": "complete", "identities": prepared.identities})
    except Exception as exc:  # noqa: BLE001
        result.put({"status": "failed", "reason": f"{type(exc).__name__}: {exc}"})


def _prepare_saved_folds_worker(checkpoint: Path, config: ProjectConfig, outer_split_file: Path,
                                inner_split_file: Path, saved_folds_file: Path, suite: Path, result: Any) -> None:
    """Prepare once and copy a verified historical T-05 fold assignment into a new suite."""
    try:
        prepared, inner = prepare_t05_training(checkpoint, config, outer_split_file, inner_split_file)
        folds = validate_tuning_folds(prepared, saved_folds_file)
        joblib.dump(prepared, suite / "prepared.joblib")
        inner.sort_values("game_id").to_csv(suite / "inner_split_game_ids.csv", index=False)
        folds.to_csv(suite / "tuning_fold_game_ids.csv", index=False)
        result.put({"status": "complete", "identities": prepared.identities,
                    "fold_assignment": str(saved_folds_file.resolve())})
    except Exception as exc:  # noqa: BLE001
        result.put({"status": "failed", "reason": f"{type(exc).__name__}: {exc}"})


def _fit_worker(checkpoint: Path, config: ProjectConfig, prepared_file: Path, role: str,
                regression_parameters: dict[str, Any] | None, classification_parameters: dict[str, Any] | None,
                tuning_metadata: dict[str, Any], result: Any) -> None:
    try:
        run = train_checkpoint(
            checkpoint, config, model_family="lightgbm", classification_strategy="multiclass",
            _prepared=joblib.load(prepared_file), regression_parameters=regression_parameters,
            classification_parameters=classification_parameters, tuning_metadata=tuning_metadata,
            progress=lambda event: result.put({"progress": {**event, "role": role}}),
        )
        result.put({"status": "complete", "run": str(run), "role": role,
                    "peak_process_working_set_bytes": _peak_memory_bytes()})
    except Exception as exc:  # noqa: BLE001
        result.put({"status": "failed", "reason": f"{type(exc).__name__}: {exc}", "role": role})


def _search_objective(suite: Path, prepared_file: Path, folds_file: Path, config: ProjectConfig,
                      objective: str, minutes: float, trial_minutes: float,
                      progress: ProgressCallback | None, max_trials: int | None = None,
                      method: str = "cfo") -> tuple[pd.DataFrame, dict[str, Any] | None, dict[str, Any]]:
    """Search one objective with a fixed candidate, durable rows, and bounded recovery."""
    if minutes <= 0 or trial_minutes <= 0:
        raise TrainingContractError("T-05 search budgets must be positive.")
    if method not in SEARCH_METHODS:
        raise TrainingContractError(f"Unsupported tuning method: {method}.")
    started, deadline = time.monotonic(), time.monotonic() + minutes * 60
    searcher_type = CFO if method == "cfo" else RandomSearch
    searcher = searcher_type(
        metric="objective", mode="min", space=SEARCH_SPACE,
        points_to_evaluate=[FIXED_PARAMETERS], time_budget_s=minutes * 60,
        cost_attr="time_total_s", seed=config.random_seed,
    )
    candidates: list[dict[str, Any]] = []
    cached: dict[str, dict[str, Any]] = {}
    trial_index = 0
    stalled = 0
    stop_reason = "time_budget_exhausted"
    while time.monotonic() < deadline and (max_trials is None or trial_index < max_trials):
        proposed = searcher.suggest(str(trial_index))
        if proposed is None:
            stalled += 1
            trial_index += 1
            if stalled >= MAX_STALLED_PROPOSALS:
                stop_reason = "stalled_after_empty_or_duplicate_suggestions"
                break
            continue
        parameters = _canonical_parameters(proposed)
        key = _parameter_key(parameters)
        if key in cached:
            cached_record = cached[key]
            searcher.on_trial_complete(str(trial_index), {
                "objective": cached_record["objective"], "time_total_s": 0.0, "config": parameters,
            })
            candidates.append({
                "method": method, "objective_name": objective, "trial": trial_index, "status": "reused",
                "objective": cached_record["objective"], "folds_completed": cached_record["folds_completed"],
                "parameters": key, "parameter_fingerprint": fingerprint(parameters), "reused_from_trial": cached_record["trial"],
                "worker_elapsed_seconds": 0.0, "elapsed_seconds": 0.0,
            })
            pd.DataFrame(candidates).to_csv(suite / f"{method}_{objective}_trials.csv", index=False)
            stalled += 1
            trial_index += 1
            if stalled >= MAX_STALLED_PROPOSALS:
                stop_reason = "stalled_after_empty_or_duplicate_suggestions"
                break
            continue
        stalled = 0
        if progress:
            progress({"phase": "tuning_trial", "method": method, "objective": objective, "trial": trial_index,
                      "elapsed_seconds": time.monotonic() - started,
                      "remaining_seconds": max(0.0, deadline - time.monotonic())})
        outcome = _run_worker(
            _trial_worker, (prepared_file, folds_file, config, objective, parameters),
            min(deadline, time.monotonic() + trial_minutes * 60),
            progress=(
                (lambda event, trial=trial_index: progress({**event, "method": method, "objective": objective, "trial": trial}))
                if progress else None
            ),
        )
        record = {"method": method, "objective_name": objective, "trial": trial_index, **outcome,
                  "elapsed_seconds": outcome.get("worker_elapsed_seconds"), "parameters": key,
                  "parameter_fingerprint": fingerprint(parameters), "reused_from_trial": None}
        candidates.append(record)
        pd.DataFrame(candidates).to_csv(suite / f"{method}_{objective}_trials.csv", index=False)
        if outcome["status"] == "complete" and outcome.get("folds_completed") == list(range(TUNING_FOLDS)):
            cached[key] = {**record, "parameters": parameters}
            searcher.on_trial_complete(str(trial_index), {"objective": outcome["objective"],
                                                          "time_total_s": outcome["worker_elapsed_seconds"],
                                                          "config": parameters})
        else:
            searcher.on_trial_complete(str(trial_index), error=True)
        trial_index += 1
    else:
        if max_trials is not None and trial_index >= max_trials:
            stop_reason = "max_trials_reached"
    table = pd.DataFrame(candidates)
    (suite / f"{method}_{objective}_leaderboard.md").write_text(
        f"# T-05 {method} {objective} leaderboard\n\nStop reason: `{stop_reason}`.\n\n" + _markdown_table(table) + "\n", encoding="utf-8",
    )
    if table.empty:
        return table, None, {"method": method, "objective": objective, "stop_reason": stop_reason,
                             "proposals": trial_index, "unique_completed_trials": 0}
    folds_completed = table.get("folds_completed", pd.Series(index=table.index, dtype=object))
    complete = table.loc[(table["status"] == "complete") & folds_completed.map(
        lambda value: value == list(range(TUNING_FOLDS)),
    )]
    if complete.empty:
        return table, None, {"method": method, "objective": objective, "stop_reason": stop_reason,
                             "proposals": trial_index, "unique_completed_trials": 0}
    selected = complete.sort_values(["objective", "trial"], kind="stable").iloc[0]
    return table, json.loads(selected["parameters"]), {
        "method": method, "objective": objective, "stop_reason": stop_reason,
        "proposals": trial_index, "unique_completed_trials": len(complete),
        "selected_trial": int(selected["trial"]), "selected_objective": float(selected["objective"]),
    }


def tune_lightgbm(
    checkpoint: Path, config: ProjectConfig, *, outer_split_file: Path, inner_split_file: Path,
    time_budget_minutes: float = 60.0, preparation_minutes: float = 5.0,
    final_minutes: float = 15.0, trial_minutes: float = 5.0,
    progress: ProgressCallback | None = None,
) -> tuple[Path, bool]:
    """Run T-05 tuning and an inner-validation fixed-versus-tuned comparison."""
    if not math.isfinite(time_budget_minutes) or time_budget_minutes <= 0:
        raise TrainingContractError("T-05 search time budget must be positive and finite.")
    validate_config(config)
    if config.model.family != "lightgbm" or config.model.classification_strategy != "multiclass":
        raise TrainingContractError("T-05 supports only LightGBM multiclass configuration.")
    if config.runtime.worker_threads != 12:
        raise TrainingContractError("T-05 requires runtime.worker_threads = 12.")
    root = config.paths.results_dir / "comparisons"
    root.mkdir(parents=True, exist_ok=True)
    suite = root / f"{datetime.now(UTC):%Y%m%d_%H%M%SZ}_{uuid.uuid4().hex[:8]}__lightgbm_tuning"
    suite.mkdir()
    from chess_complexity.run_jobs import resources
    environment = {**resources(config.paths.project_root), "worker_threads": config.runtime.worker_threads}
    preparation = _run_worker(_prepare_worker, (checkpoint.resolve(), config, outer_split_file.resolve(),
                                                inner_split_file.resolve(), suite),
                              time.monotonic() + preparation_minutes * 60)
    identities = preparation.get("identities")
    if preparation["status"] != "complete":
        _write_json(suite / "suite_metadata.json", {"status": "incomplete", "preparation": preparation,
                                                      "environment": environment})
        return suite, False
    regression_minutes = time_budget_minutes / 3
    classification_minutes = time_budget_minutes - regression_minutes
    regression_trials, regression_parameters, regression_search = _search_objective(
        suite, suite / "prepared.joblib", suite / "tuning_fold_game_ids.csv", config, "regression",
        regression_minutes, trial_minutes, progress,
    )
    classification_trials, classification_parameters, classification_search = _search_objective(
        suite, suite / "prepared.joblib", suite / "tuning_fold_game_ids.csv", config, "classification",
        classification_minutes, trial_minutes, progress,
    )
    regression_trials.to_csv(suite / "regression_trials.csv", index=False)
    classification_trials.to_csv(suite / "classification_trials.csv", index=False)
    selected = {"regression": regression_parameters, "classification": classification_parameters}
    _write_json(suite / "selected_parameters.json", selected)
    complete = all(value is not None for value in selected.values())
    final_records: list[dict[str, Any]] = []
    final_deadline = time.monotonic() + final_minutes * 60
    if complete:
        roles = (("fixed", None, None), ("tuned", regression_parameters, classification_parameters))
        for role, regression, classification in roles:
            if progress:
                progress({"phase": "final_model", "role": role,
                          "remaining_seconds": max(0.0, final_deadline - time.monotonic())})
            outcome = _run_worker(
                _fit_worker, (checkpoint, config, suite / "prepared.joblib", role, regression, classification,
                              {"engine": "flaml-cfo", "role": role, "selected_parameters": selected,
                               "fold_seed": TUNING_FOLD_SEED, "folds": TUNING_FOLDS}), final_deadline,
                progress=progress,
            )
            record = {"role": role, **outcome}
            if outcome["status"] == "complete":
                run = Path(outcome["run"])
                metadata = json.loads((run / "training_config.json").read_text(encoding="utf-8"))
                metrics = json.loads((run / "classification_metrics.json").read_text(encoding="utf-8"))
                regression_metrics = json.loads((run / "regression_metrics.json").read_text(encoding="utf-8"))
                if metadata["identities"] != identities:
                    record = {"role": role, "status": "failed", "reason": "Model identities differ from preparation."}
                else:
                    record.update({"model_run": str(run), **regression_metrics,
                                   "raw_log_loss": metrics["raw"]["log_loss"],
                                   "calibrated_log_loss": metrics["calibrated"]["log_loss"],
                                   "raw_accuracy": metrics["raw"]["accuracy"],
                                   "calibrated_accuracy": metrics["calibrated"]["accuracy"],
                                   "raw_macro_f1": metrics["raw"]["macro_f1"],
                                   "calibrated_macro_f1": metrics["calibrated"]["macro_f1"],
                                   "model_size_bytes": sum(metadata["model_size_bytes"].values()),
                                   **metadata["timings"], **metadata["feature_row_prediction_latency"]})
            final_records.append(record)
            pd.DataFrame(final_records).to_csv(suite / "tuned_vs_fixed_comparison.csv", index=False)
            if record["status"] != "complete":
                complete = False
    comparison = pd.DataFrame(final_records)
    comparison.to_csv(suite / "tuned_vs_fixed_comparison.csv", index=False)
    (suite / "tuned_vs_fixed_comparison.md").write_text(
        "# T-05 LightGBM tuning comparison\n\n"
        "Inner-validation evidence only; outer calibration and test partitions were not used.\n\n"
        + _markdown_table(comparison) + "\n", encoding="utf-8",
    )
    status = "complete" if complete and len(final_records) == 2 else "incomplete"
    _write_json(suite / "suite_metadata.json", {
        "status": status, "checkpoint": str(checkpoint.resolve()), "outer_split_file": str(outer_split_file.resolve()),
        "inner_split_file": str(inner_split_file.resolve()), "identities": identities, "preparation": preparation,
        "search_minutes": {"regression": regression_minutes, "classification": classification_minutes},
        "search": {"regression": regression_search, "classification": classification_search},
        "final_minutes": final_minutes, "trial_minutes": trial_minutes, "environment": environment,
        "selected_parameters": selected, "outer_holdouts_unused": ["calibration", "test"],
    })
    return suite, status == "complete"


def _final_record(outcome: dict[str, Any], role: str, identities: dict[str, Any]) -> dict[str, Any]:
    record = {"role": role, **outcome}
    if outcome["status"] != "complete":
        return record
    run = Path(outcome["run"])
    metadata = json.loads((run / "training_config.json").read_text(encoding="utf-8"))
    metrics = json.loads((run / "classification_metrics.json").read_text(encoding="utf-8"))
    regression_metrics = json.loads((run / "regression_metrics.json").read_text(encoding="utf-8"))
    if metadata["identities"] != identities:
        return {"role": role, "status": "failed", "reason": "Model identities differ from preparation."}
    record.update({"model_run": str(run), **regression_metrics,
                   "raw_log_loss": metrics["raw"]["log_loss"],
                   "calibrated_log_loss": metrics["calibrated"]["log_loss"],
                   "raw_accuracy": metrics["raw"]["accuracy"],
                   "calibrated_accuracy": metrics["calibrated"]["accuracy"],
                   "raw_macro_f1": metrics["raw"]["macro_f1"],
                   "calibrated_macro_f1": metrics["calibrated"]["macro_f1"],
                   "model_size_bytes": sum(metadata["model_size_bytes"].values()),
                   **metadata["timings"], **metadata["feature_row_prediction_latency"]})
    return record


def _write_search_trajectory(suite: Path, trials: pd.DataFrame) -> None:
    """Save a small, dependency-free review plot when matplotlib is available."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    complete = trials.loc[trials["status"] == "complete"].copy()
    if complete.empty:
        return
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for axis, objective in zip(axes, ("regression", "classification"), strict=True):
        rows = complete.loc[complete["objective_name"] == objective]
        for method, group in rows.groupby("method"):
            ordered = group.sort_values("trial")
            elapsed = ordered["worker_elapsed_seconds"].fillna(0).cumsum() / 60
            axis.step(elapsed, ordered["objective"].cummin(), where="post", label=method)
        axis.set(title=objective, xlabel="fit time (minutes)", ylabel="best objective")
        axis.legend()
    figure.savefig(suite / "best_objective_over_fit_time.png", dpi=150)
    plt.close(figure)


def benchmark_tuning_methods(
    checkpoint: Path, config: ProjectConfig, *, outer_split_file: Path, inner_split_file: Path,
    tuning_folds_file: Path, time_budget_minutes: float = 120.0, preparation_minutes: float = 5.0,
    final_minutes: float = 15.0, trial_minutes: float = 5.0,
    progress: ProgressCallback | None = None,
) -> tuple[Path, bool]:
    """Compare corrected FLAML CFO and random search on immutable T-05 folds."""
    if not math.isfinite(time_budget_minutes) or time_budget_minutes != 120.0:
        raise TrainingContractError("Tuning-method benchmark requires exactly 120 search minutes.")
    validate_config(config)
    if config.model.family != "lightgbm" or config.model.classification_strategy != "multiclass":
        raise TrainingContractError("Tuning-method benchmark supports only LightGBM multiclass configuration.")
    if config.runtime.worker_threads != 12:
        raise TrainingContractError("Tuning-method benchmark requires runtime.worker_threads = 12.")
    root = config.paths.results_dir / "comparisons"
    root.mkdir(parents=True, exist_ok=True)
    suite = root / f"{datetime.now(UTC):%Y%m%d_%H%M%SZ}_{uuid.uuid4().hex[:8]}__cfo_vs_random_tuning"
    suite.mkdir()
    from chess_complexity.run_jobs import resources
    environment = {**resources(config.paths.project_root), "worker_threads": config.runtime.worker_threads}
    preparation = _run_worker(
        _prepare_saved_folds_worker,
        (checkpoint.resolve(), config, outer_split_file.resolve(), inner_split_file.resolve(),
         tuning_folds_file.resolve(), suite),
        time.monotonic() + preparation_minutes * 60,
    )
    identities = preparation.get("identities")
    if preparation["status"] != "complete":
        _write_json(suite / "suite_metadata.json", {"status": "incomplete", "preparation": preparation,
                                                      "environment": environment})
        return suite, False

    allocations = (("cfo", "regression", 20.0), ("random", "regression", 20.0),
                   ("random", "classification", 40.0), ("cfo", "classification", 40.0))
    tables: list[pd.DataFrame] = []
    selections: dict[str, dict[str, dict[str, Any] | None]] = {method: {} for method in SEARCH_METHODS}
    summaries: list[dict[str, Any]] = []
    for method, objective, minutes in allocations:
        table, selected, summary = _search_objective(
            suite, suite / "prepared.joblib", suite / "tuning_fold_game_ids.csv", config, objective,
            minutes, trial_minutes, progress, method=method,
        )
        tables.append(table)
        selections[method][objective] = selected
        summaries.append(summary)
    all_trials = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()
    all_trials.to_csv(suite / "all_trials.csv", index=False)
    pd.DataFrame(summaries).to_csv(suite / "search_summary.csv", index=False)
    (suite / "search_summary.md").write_text(
        "# CFO versus random search summary\n\n" + _markdown_table(pd.DataFrame(summaries)) + "\n",
        encoding="utf-8",
    )
    _write_search_trajectory(suite, all_trials)
    _write_json(suite / "selected_parameters.json", selections)

    complete = all(selections[method].get(objective) is not None
                   for method in SEARCH_METHODS for objective in ("regression", "classification"))
    final_records: list[dict[str, Any]] = []
    final_deadline = time.monotonic() + final_minutes * 60
    roles = (("fixed", None, None),
             ("cfo", selections["cfo"].get("regression"), selections["cfo"].get("classification")),
             ("random", selections["random"].get("regression"), selections["random"].get("classification")))
    if complete:
        for role, regression, classification in roles:
            if progress:
                progress({"phase": "final_model", "role": role,
                          "remaining_seconds": max(0.0, final_deadline - time.monotonic())})
            outcome = _run_worker(
                _fit_worker, (checkpoint, config, suite / "prepared.joblib", role, regression, classification,
                              {"engine": "flaml-cfo-vs-random", "role": role,
                               "selected_parameters": selections, "fold_seed": TUNING_FOLD_SEED,
                               "folds": TUNING_FOLDS}), final_deadline, progress=progress,
            )
            record = _final_record(outcome, role, identities)
            final_records.append(record)
            pd.DataFrame(final_records).to_csv(suite / "cfo_vs_random_comparison.csv", index=False)
            complete = complete and record["status"] == "complete"
    comparison = pd.DataFrame(final_records)
    comparison.to_csv(suite / "cfo_vs_random_comparison.csv", index=False)
    (suite / "cfo_vs_random_comparison.md").write_text(
        "# CFO versus random search\n\n"
        "Inner-validation evidence only; outer calibration and test partitions were not used.\n\n"
        + _markdown_table(comparison) + "\n", encoding="utf-8",
    )
    status = "complete" if complete and len(final_records) == 3 else "incomplete"
    _write_json(suite / "suite_metadata.json", {
        "status": status, "checkpoint": str(checkpoint.resolve()),
        "outer_split_file": str(outer_split_file.resolve()), "inner_split_file": str(inner_split_file.resolve()),
        "tuning_folds_file": str(tuning_folds_file.resolve()), "identities": identities,
        "preparation": preparation, "search_minutes": {"cfo": {"regression": 20.0, "classification": 40.0},
                                                          "random": {"regression": 20.0, "classification": 40.0}},
        "final_minutes": final_minutes, "trial_minutes": trial_minutes, "environment": environment,
        "search": summaries, "selected_parameters": selections,
        "outer_holdouts_unused": ["calibration", "test"],
    })
    return suite, status == "complete"

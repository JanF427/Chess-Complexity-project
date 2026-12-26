"""Bounded, reproducible TreeSHAP reports for completed LightGBM runs."""

from __future__ import annotations

import html
import json
import math
import tempfile
import time
import uuid
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import chess
import chess.svg
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from threadpoolctl import threadpool_limits

from chess_complexity.checkpoints import METADATA_NAME, fingerprint, load_checkpoint, sha256_file
from chess_complexity.config import ProjectConfig, validate_config
from chess_complexity.inference.scoring import model_feature_contract
from chess_complexity.modeling.training import (
    TrainingContractError,
    _check_predictions,
    _numeric_features,
    _run_worker,
    assign_splits,
    load_model_run,
)

# This is still before the first figure is created; force avoids a desktop backend
# being selected when the report command runs unattended on Windows.
matplotlib.use("Agg", force=True)


REPORT_VERSION = 3
DEFAULT_SAMPLE_SIZE = 1_000
DEFAULT_SAMPLE_SEED = 46
DEFAULT_TIME_BUDGET_MINUTES = 20.0
TOP_FEATURES = 20
LOCAL_FEATURES = 12


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TrainingContractError(f"Could not read required JSON artifact: {path}") from exc
    if not isinstance(value, dict):
        raise TrainingContractError(f"Required JSON artifact is not an object: {path}")
    return value


def _softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - values.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def _check_deadline(deadline: float) -> None:
    if time.monotonic() >= deadline:
        raise ExplanationTimeout("SHAP explanation time budget exhausted.")


class ExplanationTimeout(TrainingContractError):
    """The entire analysis, including loading and reporting, exceeded its budget."""


def _class_labels(raw_cpl: pd.Series, config: ProjectConfig) -> np.ndarray:
    labels = np.full(len(raw_cpl), -1, dtype=int)
    values = raw_cpl.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise TrainingContractError("Observed CPL contains missing or nonfinite values.")
    memberships = np.zeros(len(values), dtype=int)
    for index, band in enumerate(config.targets.bands):
        mask = np.ones(len(values), dtype=bool)
        if band.minimum is not None:
            mask &= values >= band.minimum
        if band.maximum is not None:
            mask &= values < band.maximum
        labels[mask] = index
        memberships += mask
    if (memberships != 1).any():
        raise TrainingContractError("Explanation rows do not map to exactly one configured CPL band.")
    return labels


def _run_split(run: Path, checkpoint_games: set[Any]) -> pd.DataFrame:
    split_file = run / "split_game_ids.csv"
    if not split_file.is_file():
        raise TrainingContractError(f"Saved model run has no split file: {run}")
    split = pd.read_csv(split_file)
    expected = ["game_id", "preassigned_data_split"]
    if list(split.columns) != expected or split.isna().any().any() or split.game_id.duplicated().any():
        raise TrainingContractError("Saved model split schema is invalid.")
    if not set(split.game_id).issubset(checkpoint_games):
        raise TrainingContractError("Saved model split contains games outside the checkpoint.")
    if set(split.preassigned_data_split) != {"train", "calibration", "test"}:
        raise TrainingContractError("Saved model split must contain exactly train, calibration, and test partitions.")
    return split.sort_values("game_id").reset_index(drop=True)


def _validate_runs(
    runs: tuple[Path, ...], checkpoint: Path, frame: pd.DataFrame, config: ProjectConfig,
) -> tuple[list[dict[str, Any]], list[str], list[str], pd.DataFrame]:
    checkpoint_meta = _read_json(checkpoint / METADATA_NAME)
    expected_sha = checkpoint_meta.get("checkpoint_sha256")
    if not isinstance(expected_sha, str):
        raise TrainingContractError("Checkpoint metadata has no valid artifact identity.")
    if not {"game_id", "source_game_id"}.issubset(frame.columns):
        raise TrainingContractError("Checkpoint requires game and source-game identities for split exclusion.")
    checkpoint_games = set(frame.game_id)
    # Reconstruct the configured outer assignment and verify its saved identity.
    # Only game metadata is needed; the multi-million-row feature matrix stays untouched.
    keys = ["game_id", "source_game_id"]
    if config.source_format == "maia_stockfish":
        keys.append("source_split")
    outer = assign_splits(frame[keys].drop_duplicates(), config)
    outer = outer[["game_id", "preassigned_data_split"]].sort_values("game_id")
    outer_identity = fingerprint({"games": outer.to_dict("records")})
    outer_train = set(outer.loc[outer.preassigned_data_split == "train", "game_id"])
    run_data: list[dict[str, Any]] = []
    expected_columns: list[str] | None = None
    expected_classes: list[str] | None = None
    expected_split: pd.DataFrame | None = None
    expected_identity: dict[str, Any] | None = None
    for run in runs:
        regression, raw_classifier, calibrated, columns, classes = load_model_run(run)
        metadata = _read_json(run / "training_config.json")
        if metadata.get("model_family") != "lightgbm" or metadata.get("classification_strategy") != "multiclass":
            raise TrainingContractError("T-07 supports completed multiclass LightGBM model runs only.")
        if metadata.get("evaluation_partition") != "inner_validation":
            raise TrainingContractError("T-07 requires a saved inner-validation model run.")
        if metadata.get("checkpoint", {}).get("sha256") != expected_sha:
            raise TrainingContractError("Saved model checkpoint identity disagrees with the supplied checkpoint.")
        if metadata.get("identities", {}).get("target") != fingerprint(asdict(config.targets)):
            raise TrainingContractError("Saved model target identity disagrees with the supplied configuration.")
        if (fingerprint(metadata.get("target")) != fingerprint(asdict(config.targets))
                or classes != [band.name for band in config.targets.bands]):
            raise TrainingContractError("Saved target definitions or five-class ordering disagree with configuration.")
        if metadata.get("identities", {}).get("feature_order") != fingerprint({"columns": columns}):
            raise TrainingContractError("Saved model feature-order identity is invalid.")
        _, extension, history = model_feature_contract(
            checkpoint, metadata, checkpoint_meta.get("predictor_columns"), columns,
        )
        if metadata.get("identities", {}).get("checkpoint") != metadata.get("checkpoint"):
            raise TrainingContractError("Saved checkpoint identities disagree internally.")
        split = _run_split(run, checkpoint_games)
        identities = metadata.get("identities", {})
        if fingerprint({"games": split.to_dict("records")}) != identities.get("split"):
            raise TrainingContractError("Saved split content disagrees with its identity.")
        if identities.get("outer_split") != outer_identity or set(split.game_id) != outer_train:
            raise TrainingContractError("Inner split cannot be verified as covering only the configured outer training games.")
        if expected_columns is None:
            expected_columns, expected_classes, expected_split = columns, classes, split
            expected_identity = metadata.get("identities")
        elif (columns != expected_columns or classes != expected_classes
              or not split.equals(expected_split) or metadata.get("identities") != expected_identity):
            raise TrainingContractError("The supplied model runs do not share checkpoint, target, feature order, and split identities.")
        run_data.append({
            "path": run, "name": run.name, "metadata": metadata, "regression": regression,
            "raw_classifier": raw_classifier, "calibrated": calibrated,
            "extension": extension, "history": history,
        })
    assert expected_columns is not None and expected_classes is not None and expected_split is not None
    return run_data, expected_columns, expected_classes, expected_split


def _sample_rows(
    frame: pd.DataFrame, split: pd.DataFrame, columns: list[str], config: ProjectConfig, size: int, seed: int,
) -> pd.DataFrame:
    required = {"game_id", "ply_number", "raw_cpl", "pre_fen", "MoveUCI", *columns}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise TrainingContractError("Checkpoint is missing explanation fields: " + ", ".join(missing[:5]))
    validation_games = split.loc[split.preassigned_data_split == "test", "game_id"]
    eligible = frame.game_id.isin(validation_games)
    if config.source_format == "maia_stockfish":
        eligible &= frame["scored_eligible"]
    candidates = frame.loc[eligible, list(dict.fromkeys([
        "game_id", "ply_number", "raw_cpl", "pre_fen", "MoveUCI", *columns,
    ]))]
    candidates = candidates.sort_values(["game_id", "ply_number"], kind="stable")
    if candidates[["game_id", "ply_number"]].isna().any().any():
        raise TrainingContractError("Explanation candidates have missing game/ply identities.")
    if len(candidates) < size:
        raise TrainingContractError(f"Requested {size} SHAP rows but inner validation has only {len(candidates)} rows.")
    if candidates.duplicated(["game_id", "ply_number"]).any():
        raise TrainingContractError("Explanation candidates have duplicate game/ply identities.")
    selected = np.random.default_rng(seed).choice(len(candidates), size=size, replace=False)
    sample = candidates.iloc[selected].copy()
    sample["preassigned_data_split"] = "test"
    sample["observed_class"] = _class_labels(sample.raw_cpl, config)
    return sample.sort_values(["game_id", "ply_number"], kind="stable").reset_index(drop=True)


def _set_threads(model: Any, threads: int, seen: set[int] | None = None) -> None:
    """Override saved thread counts in both sklearn wrappers and native SHAP calls."""
    seen = set() if seen is None else seen
    if id(model) in seen:
        return
    seen.add(id(model))
    if type(model).__module__.startswith("lightgbm"):
        model.set_params(n_jobs=threads, num_threads=threads)
        model.booster_.params["num_threads"] = threads
    estimator = getattr(model, "estimator", None)
    if estimator is not None:
        _set_threads(estimator, threads, seen)
    for calibrated in getattr(model, "calibrated_classifiers_", []):
        _set_threads(calibrated, threads, seen)


def _explain_model(
    model: dict[str, Any], features: pd.DataFrame, deadline: float,
) -> dict[str, np.ndarray]:
    _check_deadline(deadline)
    regressor, classifier = model["regression"], model["raw_classifier"]
    reg_explainer = shap.TreeExplainer(regressor, model_output="raw", feature_perturbation="tree_path_dependent")
    class_explainer = shap.TreeExplainer(classifier, model_output="raw", feature_perturbation="tree_path_dependent")
    regression_values, regression_base = [], []
    classification_values, classification_base = [], []
    regression_prediction, raw_scores = [], []
    raw_probabilities, calibrated_probabilities = [], []
    # Batching keeps deadline checks and memory use explicit for larger requested samples.
    for start in range(0, len(features), 128):
        _check_deadline(deadline)
        batch = features.iloc[start:start + 128]
        regression = reg_explainer(batch, check_additivity=True)
        _check_deadline(deadline)
        classification = class_explainer(batch, check_additivity=True)
        regression_values.append(np.asarray(regression.values, dtype=float))
        regression_base.append(np.asarray(regression.base_values, dtype=float).reshape(-1))
        classification_values.append(np.asarray(classification.values, dtype=float))
        classification_base.append(np.asarray(classification.base_values, dtype=float))
        regression_prediction.append(np.asarray(regressor.predict(batch), dtype=float))
        raw_scores.append(np.asarray(classifier.predict(batch, raw_score=True), dtype=float))
        raw_probabilities.append(np.asarray(classifier.predict_proba(batch), dtype=float))
        calibrated_probabilities.append(np.asarray(model["calibrated"].predict_proba(batch), dtype=float))
    values = {
        "regression_values": np.concatenate(regression_values),
        "regression_base": np.concatenate(regression_base),
        "classification_values": np.concatenate(classification_values),
        "classification_base": np.concatenate(classification_base),
    }
    rows, feature_count = features.shape
    if (values["regression_values"].shape != (rows, feature_count)
            or values["classification_values"].shape != (rows, feature_count, 5)
            or values["classification_base"].shape != (rows, 5)):
        raise TrainingContractError("TreeSHAP returned an unexpected regression or multiclass shape.")
    raw_scores_array = np.concatenate(raw_scores)
    raw_probabilities_array = np.concatenate(raw_probabilities)
    calibrated_probabilities_array = np.concatenate(calibrated_probabilities)
    regression_prediction_array = np.concatenate(regression_prediction)
    _check_predictions(regression_prediction_array, raw_probabilities_array, rows, 5)
    _check_predictions(regression_prediction_array, calibrated_probabilities_array, rows, 5)
    if (values["regression_base"].shape != (rows,) or raw_scores_array.shape != (rows, 5)
            or not all(np.isfinite(value).all() for value in values.values())
            or not np.isfinite(raw_scores_array).all()):
        raise TrainingContractError("TreeSHAP produced invalid baselines or raw scores.")
    reconstructed_regression = values["regression_base"] + values["regression_values"].sum(axis=1)
    reconstructed_scores = values["classification_base"] + values["classification_values"].sum(axis=1)
    if (not np.isfinite(np.concatenate([values["regression_values"].ravel(), values["classification_values"].ravel()])).all()
            or not np.allclose(reconstructed_regression, regression_prediction_array, rtol=1e-6, atol=1e-8)
            or not np.allclose(reconstructed_scores, raw_scores_array, rtol=1e-6, atol=1e-8)
            or not np.allclose(_softmax(reconstructed_scores), raw_probabilities_array, rtol=1e-6, atol=1e-8)):
        raise TrainingContractError("TreeSHAP contributions do not reconstruct the saved model outputs.")
    _check_deadline(deadline)
    return values | {
        "regression_prediction": regression_prediction_array, "raw_scores": raw_scores_array,
        "raw_probabilities": raw_probabilities_array, "calibrated_probabilities": calibrated_probabilities_array,
    }


def _global_table(values: np.ndarray, features: pd.DataFrame, output: str, model: str) -> pd.DataFrame:
    means = np.mean(np.abs(values), axis=0)
    directions = []
    for index in range(features.shape[1]):
        feature = features.iloc[:, index].reset_index(drop=True)
        contribution = pd.Series(values[:, index])
        if feature.nunique(dropna=True) < 2 or contribution.nunique(dropna=True) < 2:
            directions.append(np.nan)
        else:
            directions.append(feature.corr(contribution, method="spearman"))
    directions = np.asarray(directions)
    table = pd.DataFrame({
        "model": model, "output": output, "feature": features.columns,
        "mean_abs_shap": means, "mean_shap": values.mean(axis=0),
        "feature_shap_spearman": directions,
    }).sort_values(["mean_abs_shap", "feature"], ascending=[False, True], kind="stable").reset_index(drop=True)
    table["rank"] = table.mean_abs_shap.rank(ascending=False, method="average")
    table["direction"] = np.select(
        [table.feature_shap_spearman.isna(), table.feature_shap_spearman == 0, table.feature_shap_spearman > 0],
        ["direction unavailable", "no monotonic association", "higher feature tends to raise score"],
        default="higher feature tends to lower score",
    )
    return table


def _global_chart(table: pd.DataFrame, destination: Path) -> None:
    display = table.head(TOP_FEATURES).iloc[::-1]
    colors = np.where(
        display.feature_shap_spearman.isna(), "#777777",
        np.where(display.feature_shap_spearman >= 0, "#b2182b", "#2166ac"),
    )
    figure, axis = plt.subplots(figsize=(10, 7))
    axis.barh(display.feature, display.mean_abs_shap, color=colors)
    axis.set(
        xlabel="Mean absolute SHAP value",
        title=f"{table.model.iloc[0]} — {table.output.iloc[0]}\nred: higher feature raises score; blue: lowers; gray: unavailable",
    )
    figure.tight_layout()
    figure.savefig(destination, dpi=160)
    plt.close(figure)


def _direction_chart(table: pd.DataFrame, features: pd.DataFrame, values: np.ndarray, destination: Path) -> None:
    """Show actual per-row contributions; color encodes within-feature percentile."""
    display = table.head(TOP_FEATURES).iloc[::-1]
    figure, axis = plt.subplots(figsize=(11, 8))
    rng = np.random.default_rng(46)
    for y, feature in enumerate(display.feature):
        x = values[:, features.columns.get_loc(feature)]
        percentiles = features[feature].rank(pct=True).to_numpy()
        jitter = rng.uniform(-.27, .27, len(x))
        valid = np.isfinite(percentiles)
        points = axis.scatter(x[valid], y + jitter[valid], c=percentiles[valid],
                              cmap="coolwarm", vmin=0, vmax=1, s=7, alpha=.55)
        axis.scatter(x[~valid], y + jitter[~valid], color="#777777", s=9, marker="x")
    axis.set_yticks(range(len(display)), display.feature)
    axis.axvline(0, color="black", linewidth=.7)
    axis.set(xlabel="SHAP contribution to log-CPL" if table.output.iloc[0] == "log_cpl" else "SHAP contribution to raw class score",
             title=f"{table.model.iloc[0]} — {table.output.iloc[0]} direction")
    figure.colorbar(points, ax=axis, label="Feature percentile: blue = low, red = high; gray = missing")
    figure.tight_layout()
    figure.savefig(destination, dpi=140)
    plt.close(figure)


def _local_chart(features: pd.Series, contributions: np.ndarray, title: str, destination: Path, baseline: float) -> None:
    order = np.argsort(np.abs(contributions))[-LOCAL_FEATURES:]
    order = order[np.argsort(contributions[order])]
    labels = [f"{features.index[i]} = {features.iloc[i]:.3g}" for i in order]
    shown = contributions[order]
    if len(order) < len(contributions):
        labels.append("All remaining features")
        shown = np.append(shown, contributions.sum() - shown.sum())
    colors = np.where(shown >= 0, "#b2182b", "#2166ac")
    figure, axis = plt.subplots(figsize=(11, 6))
    axis.barh(labels, shown, color=colors)
    axis.axvline(0, color="black", linewidth=.8)
    axis.set(xlabel="SHAP contribution", title=f"{title}\nBaseline {baseline:.5f} + contributions {contributions.sum():.5f} = {baseline + contributions.sum():.5f}")
    figure.tight_layout()
    figure.savefig(destination, dpi=160)
    plt.close(figure)


def _select_examples(sample: pd.DataFrame, mean_losses: np.ndarray, classes: list[str]) -> pd.DataFrame:
    rows: list[pd.Series] = []
    available = sample.copy()
    available["mean_classification_log_loss"] = mean_losses
    available["observed_log_cpl"] = np.log1p(available.raw_cpl.clip(lower=0))
    for index, name in enumerate(classes):
        candidates = available.loc[available.observed_class == index].copy()
        if len(candidates) < 2:
            raise TrainingContractError(f"Sample does not contain two distinct positions for CPL band {name}.")
        median = candidates.observed_log_cpl.median()
        nearest = candidates.assign(distance=(candidates.observed_log_cpl - median).abs()).sort_values(
            ["distance", "game_id", "ply_number"], kind="stable"
        ).iloc[0].copy()
        nearest["example_kind"] = "near_band_median"
        nearest["observed_band"] = name
        rows.append(nearest)
        remaining = candidates.loc[~((candidates.game_id == nearest.game_id) & (candidates.ply_number == nearest.ply_number))]
        worst = remaining.sort_values(["mean_classification_log_loss", "game_id", "ply_number"], ascending=[False, True, True], kind="stable").iloc[0].copy()
        worst["example_kind"] = "largest_mean_classification_log_loss"
        worst["observed_band"] = name
        rows.append(worst)
    result = pd.DataFrame(rows).reset_index(drop=True)
    if result.duplicated(["game_id", "ply_number"]).any():
        raise TrainingContractError("Local-example selection did not produce distinct positions.")
    return result


def _html_table(frame: pd.DataFrame, limit: int | None = None) -> str:
    view = frame if limit is None else frame.head(limit)
    return view.to_html(index=False, escape=True, border=0, classes="data")


def _board_svg(fen: str) -> str:
    try:
        return chess.svg.board(chess.Board(fen), size=340)
    except ValueError as exc:
        raise TrainingContractError("Saved local example has an invalid pre-move FEN.") from exc


def _write_report(
    directory: Path, metadata: dict[str, Any], globals_: pd.DataFrame, comparison: pd.DataFrame,
    examples: pd.DataFrame, predictions: pd.DataFrame, classes: list[str], chart_names: list[str],
) -> None:
    sections = [
        "<!doctype html><html><head><meta charset='utf-8'><title>T-07 SHAP report</title>",
        "<style>body{font-family:Arial,sans-serif;margin:2rem;max-width:1500px}table{border-collapse:collapse;margin:1rem 0}th,td{border:1px solid #ccc;padding:.35rem;text-align:left}img{max-width:100%;height:auto}.example{border-top:2px solid #555;margin-top:2rem;padding-top:1rem}.charts{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:1rem}.charts img{width:100%}.scroll{overflow:auto}pre{white-space:pre-wrap;overflow-wrap:anywhere}@media(max-width:800px){.charts{grid-template-columns:1fr}}</style></head><body>",
        "<h1>T-07 SHAP explanation report</h1>",
        "<p>SHAP values explain raw model outputs: log-CPL for regression and class scores for classification. Calibrated probabilities are displayed for context but are not attributed. Correlated features can share attribution; these results describe model behavior, not causes of human errors.</p>",
        "<p>CPL values are in pawn units; regression explains log1p(CPL clipped to the saved cap). The TreeSHAP reference uses training-path counts recorded in each fitted tree. Red/blue ranking bars summarize the sign of a Spearman association, while the direction plots show individual sampled contributions and can reveal nonlinear patterns.</p>",
        "<p>Export tables: <a href='global_feature_rankings.csv'>all rankings</a> · <a href='model_comparison.csv'>comparison</a> · <a href='sampled_positions.csv'>sample keys</a> · <a href='sampled_features.csv'>sample features</a> · <a href='local_contributions.csv'>all local contributions</a> · <a href='verification.json'>reconstruction checks</a>. Charts and boards are individual image files. Final total runtime is in <a href='completion.json'>completion.json</a>.</p>",
        "<details><summary>Provenance and exact feature order</summary><pre>" + html.escape(json.dumps({key: value for key, value in metadata.items() if key != "elapsed_seconds"}, indent=2)) + "</pre></details>",
        ("<h2>Model comparison</h2>" + _html_table(comparison)
         + "<p>Overlap counts shared top-20 features. Rank correlation uses average ranks for tied importances, including unused features. These measure agreement on this sample and do not identify a winning model.</p>"
         if not comparison.empty else "<p>Single-model explanation; no model comparison was requested.</p>"),
        ("<p>Maia-derived features are cached inputs to LightGBM. These attributions explain LightGBM, not the Maia neural network. Maia evidence remains preliminary because training-data overlap has not been excluded.</p>"
         if any(item["identities"].get("feature_extension") for item in metadata["model_identities"]) else ""),
        "<h2>Global feature rankings</h2>",
    ]
    for output in ["log_cpl", *classes]:
        sections.append(f"<h3>{html.escape(output)}</h3><div class='charts'>")
        for suffix in (f"_{output}.png", f"_{output}_direction.png"):
            for name in chart_names:
                if name.endswith(suffix):
                    sections.append(f"<a href='charts/{html.escape(name)}'><img src='charts/{html.escape(name)}' alt='{html.escape(name)}'></a>")
        sections.append("</div>")
    sections.extend(["<details><summary>Complete feature rankings</summary><div class='scroll'>", _html_table(globals_), "</div></details>"])
    boards = directory / "boards"
    boards.mkdir()
    for index, example in examples.iterrows():
        key = f"example_{index + 1:02d}"
        row_predictions = predictions.loc[(predictions.game_id == example.game_id) & (predictions.ply_number == example.ply_number)]
        (boards / f"{key}.svg").write_text(_board_svg(example.pre_fen), encoding="utf-8")
        display_predictions = row_predictions.drop(columns=["game_id", "ply_number", "pre_fen", "MoveUCI", "raw_cpl", "observed_class"]).set_index("model").T.reset_index(names="prediction")
        sections.extend([
            f"<div class='example'><h2>{key}: {html.escape(str(example.observed_band))} — {html.escape(str(example.example_kind))}</h2>",
            f"<a href='boards/{key}.svg'><img width='340' src='boards/{key}.svg' alt='Pre-move chessboard for {key}'></a>",
            f"<p>Game {html.escape(str(example.game_id))}, ply {int(example.ply_number)}, move {html.escape(str(example.MoveUCI))}, observed CPL {float(example.raw_cpl):.3f} pawns.</p>",
            "<div class='scroll'>" + _html_table(display_predictions) + "</div>",
            "<div class='charts'>",
        ])
        for model_name in sorted(row_predictions.model.unique()):
            safe = model_name.replace(" ", "_")
            sections.append(f"<img src='charts/{key}_{safe}_regression.png' alt='{key} {safe} regression'>")
            sections.append(f"<img src='charts/{key}_{safe}_{html.escape(str(example.observed_band))}.png' alt='{key} {safe} class score'>")
        sections.append("</div></div>")
    sections.append("</body></html>")
    (directory / "report.html").write_text("\n".join(sections), encoding="utf-8")


def explain_models(
    model_runs: tuple[Path, ...], checkpoint: Path, config: ProjectConfig, *, sample_size: int = DEFAULT_SAMPLE_SIZE,
    sample_seed: int = DEFAULT_SAMPLE_SEED, time_budget_minutes: float = DEFAULT_TIME_BUDGET_MINUTES,
    worker_threads: int = 12, feature_extension: Path | None = None,
) -> Path:
    """Enforce the loading/analysis/report deadline in a disposable spawned process."""
    validate_config(config)
    if (sample_size <= 0 or worker_threads <= 0 or sample_seed < 0
            or not math.isfinite(time_budget_minutes) or time_budget_minutes <= 0):
        raise TrainingContractError("SHAP sample size, worker threads, and time budget must be positive.")
    if len(model_runs) not in (1, 2) or len({path.resolve() for path in model_runs}) != len(model_runs):
        raise TrainingContractError("One or two distinct saved model runs are required.")
    if len({path.name for path in model_runs}) != len(model_runs):
        raise TrainingContractError("Model run basenames must be distinct to prevent output collisions.")
    started = time.monotonic()
    deadline = started + time_budget_minutes * 60
    checkpoint, runs = checkpoint.resolve(), tuple(path.resolve() for path in model_runs)
    root = config.paths.results_dir / "explanations"
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%SZ")
    final = root / f"{stamp}_{uuid.uuid4().hex[:8]}__shap_explanations"
    temporary = Path(tempfile.mkdtemp(prefix=".shap-", dir=root))
    status = "failed"
    try:
        outcome = _run_worker(_analysis_worker, (
            runs, checkpoint, config, sample_size, sample_seed, worker_threads,
            temporary, started, deadline, feature_extension,
        ), deadline)
        status = outcome.get("status", "failed")
        if status != "complete":
            error = outcome.get("reason", "Explanation worker failed without a reason.")
            if status in {"timed_out", "unstarted"}:
                status = "timed_out"
                raise ExplanationTimeout(error)
            raise TrainingContractError(error)
        _check_deadline(deadline)
        # Only the parent can mark completion; killed workers leave inspectable partial output.
        provenance = _read_json(temporary / "provenance.json")
        provenance["elapsed_seconds"] = time.monotonic() - started
        (temporary / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
        (temporary / "completion.json").write_text(json.dumps({
            "status": "complete", "elapsed_seconds": time.monotonic() - started,
            "time_budget_minutes": time_budget_minutes,
        }, indent=2), encoding="utf-8")
        _check_deadline(deadline)
        temporary.replace(final)
        return final
    except BaseException as exc:
        status = "timed_out" if isinstance(exc, ExplanationTimeout) else "failed"
        failure = {"status": status, "error": f"{type(exc).__name__}: {exc}", "elapsed_seconds": time.monotonic() - started}
        (temporary / "completion.json").write_text(json.dumps(failure, indent=2), encoding="utf-8")
        failed = final.with_name(final.name + "_" + status)
        temporary.replace(failed)
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        raise TrainingContractError(f"{exc} Partial evidence: {failed}") from exc


def _analysis_worker(
    runs: tuple[Path, ...], checkpoint: Path, config: ProjectConfig, sample_size: int,
    sample_seed: int, worker_threads: int, temporary: Path, started: float, deadline: float,
    feature_extension: Path | None, result: Any,
) -> None:
    try:
        _check_deadline(deadline)
        frame = load_checkpoint(checkpoint, config)
        run_data, columns, classes, split = _validate_runs(runs, checkpoint, frame, config)
        parent = _read_json(checkpoint / METADATA_NAME)
        sample = _sample_rows(frame, split, parent["predictor_columns"], config, sample_size, sample_seed)
        history = run_data[0]["history"]
        if history is not None:
            sample = history.attach(sample, frame)
        del frame
        extension = run_data[0]["extension"]
        if feature_extension is not None and extension is None:
            raise TrainingContractError("A feature extension override requires a Maia-enabled model.")
        if extension is not None:
            from chess_complexity.maia.inference import cached_rows

            sample = cached_rows(extension, sample, parent, feature_extension)
        _check_deadline(deadline)
        features = _numeric_features(sample[columns])
        charts = temporary / "charts"
        charts.mkdir()
        all_globals, all_predictions, results = [], [], {}
        with threadpool_limits(limits=worker_threads):
            for model in run_data:
                _check_deadline(deadline)
                for estimator in (model["regression"], model["raw_classifier"], model["calibrated"]):
                    _set_threads(estimator, worker_threads)
                values = _explain_model(model, features, deadline)
                results[model["name"]] = values
                np.savez_compressed(temporary / f"{model['name']}_shap_values.npz", **values)
                tables = [_global_table(values["regression_values"], features, "log_cpl", model["name"])]
                for index, name in enumerate(classes):
                    tables.append(_global_table(values["classification_values"][:, :, index], features, name, model["name"]))
                for table in tables:
                    _check_deadline(deadline)
                    all_globals.append(table)
                    _global_chart(table, charts / f"{model['name']}_{table.output.iloc[0]}.png")
                    output = table.output.iloc[0]
                    contributions = values["regression_values"] if output == "log_cpl" else values["classification_values"][:, :, classes.index(output)]
                    _direction_chart(table, features, contributions, charts / f"{model['name']}_{output}_direction.png")
                data = sample[["game_id", "ply_number", "pre_fen", "MoveUCI", "raw_cpl", "observed_class"]].copy()
                data["model"] = model["name"]
                data["predicted_log_cpl"] = values["regression_prediction"]
                data["predicted_capped_cpl"] = np.expm1(np.clip(values["regression_prediction"], 0, np.log1p(config.targets.regression_cpl_cap_pawns)))
                for index, name in enumerate(classes):
                    data[f"raw_score_{name}"] = values["raw_scores"][:, index]
                    data[f"raw_probability_{name}"] = values["raw_probabilities"][:, index]
                    data[f"calibrated_probability_{name}"] = values["calibrated_probabilities"][:, index]
                all_predictions.append(data)
        globals_ = pd.concat(all_globals, ignore_index=True)
        predictions = pd.concat(all_predictions, ignore_index=True)
        mean_losses = np.mean(np.stack([
            -np.log(np.clip(results[name]["raw_probabilities"][np.arange(len(sample)), sample.observed_class.to_numpy()], 1e-15, 1))
            for name in results
        ]), axis=0)
        examples = _select_examples(sample, mean_losses, classes)
        local_contributions = []
        for example_index, example in examples.iterrows():
            _check_deadline(deadline)
            source_index = sample.index[(sample.game_id == example.game_id) & (sample.ply_number == example.ply_number)][0]
            for model in run_data:
                values = results[model["name"]]
                safe_name = model["name"].replace(" ", "_")
                key = f"example_{example_index + 1:02d}_{safe_name}"
                _local_chart(features.iloc[source_index], values["regression_values"][source_index], f"{model['name']} — log-CPL", charts / f"{key}_regression.png", values["regression_base"][source_index])
                _local_chart(features.iloc[source_index], values["classification_values"][source_index, :, int(example.observed_class)], f"{model['name']} — {example.observed_band} raw score", charts / f"{key}_{example.observed_band}.png", values["classification_base"][source_index, int(example.observed_class)])
                for output_index, output in enumerate(["log_cpl", *classes]):
                    contribution = values["regression_values"][source_index] if output_index == 0 else values["classification_values"][source_index, :, output_index - 1]
                    baseline = values["regression_base"][source_index] if output_index == 0 else values["classification_base"][source_index, output_index - 1]
                    local_contributions.append(pd.DataFrame({
                        "game_id": example.game_id, "ply_number": example.ply_number,
                        "model": model["name"], "output": output, "baseline": baseline,
                        "feature": columns, "feature_value": features.iloc[source_index].to_numpy(), "shap_value": contribution,
                    }))
        comparison_rows = []
        outputs = ["log_cpl", *classes]
        left = run_data[0]["name"]
        right = run_data[1]["name"] if len(run_data) == 2 else None
        for output in outputs if right is not None else []:
            left_table = globals_.loc[(globals_.model == left) & (globals_.output == output)].set_index("feature")
            right_table = globals_.loc[(globals_.model == right) & (globals_.output == output)].set_index("feature")
            top_left, top_right = set(left_table.head(TOP_FEATURES).index), set(right_table.head(TOP_FEATURES).index)
            comparison_rows.append({"output": output, "left_model": left, "right_model": right,
                                    "top_20_overlap": len(top_left & top_right), "top_20_jaccard": len(top_left & top_right) / len(top_left | top_right),
                                    "rank_spearman": left_table["rank"].corr(right_table["rank"], method="spearman")})
        comparison = pd.DataFrame(comparison_rows, columns=[
            "output", "left_model", "right_model", "top_20_overlap", "top_20_jaccard", "rank_spearman",
        ])
        sample_columns = ["game_id", "ply_number", "pre_fen", "MoveUCI", "raw_cpl", "observed_class", "preassigned_data_split"]
        sample[sample_columns].to_csv(temporary / "sampled_positions.csv", index=False)
        sample[["game_id", "ply_number", *columns]].to_csv(temporary / "sampled_features.csv", index=False)
        split.to_csv(temporary / "inner_split_game_ids.csv", index=False)
        pd.concat(local_contributions, ignore_index=True).to_csv(temporary / "local_contributions.csv", index=False)
        globals_.to_csv(temporary / "global_feature_rankings.csv", index=False)
        comparison.to_csv(temporary / "model_comparison.csv", index=False)
        examples.to_csv(temporary / "local_examples.csv", index=False)
        predictions.to_csv(temporary / "sample_predictions.csv", index=False)
        provenance = {
            "report_version": REPORT_VERSION, "status": "complete", "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "model_runs": [str(path) for path in runs], "checkpoint": str(checkpoint),
            "feature_extension": str((feature_extension or Path(extension["path"])).resolve()) if extension else None,
            "model_identities": [{"name": model["name"], "tuning_role": (model["metadata"].get("tuning") or {}).get("role"),
                                  "identities": model["metadata"]["identities"],
                                  "artifact_manifest": _read_json(model["path"] / "artifact_manifest.json")} for model in run_data],
            "sample_size": sample_size, "sample_seed": sample_seed, "sample_partition": "inner_validation_test",
            "sampling": "Uniform move rows without replacement; candidates ordered by game/ply; outer calibration/test excluded.",
            "example_selection": "Per observed band: nearest median log1p(max(raw CPL, 0)), then largest mean raw-probability log loss among remaining rows; ties by game/ply.",
            "feature_order": columns, "class_order": classes,
            "shap": {"version": shap.__version__, "model_output": "raw", "feature_perturbation": "tree_path_dependent"},
            "units": {"regression": "log1p(CPL in pawns clipped to [0, cap])", "classification": "raw class score", "displayed_cpl": "pawns"},
            "target": asdict(config.targets),
            "reference_distribution": "Training-path counts recorded in each fitted tree; no background dataset.",
            "time_budget_minutes": (deadline - started) / 60,
            "worker_threads": worker_threads, "elapsed_seconds": time.monotonic() - started,
            "limitations": "Correlated features can share attribution. SHAP explanations describe model behavior and do not establish causes of human mistakes.",
        }
        _write_report(temporary, provenance, globals_, comparison, examples, predictions, classes, sorted(path.name for path in charts.glob("*.png") if path.name.startswith(tuple(model["name"] for model in run_data))))
        (temporary / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
        verification = {}
        for name, values in results.items():
            reconstructed = values["classification_base"] + values["classification_values"].sum(axis=1)
            verification[name] = {
                "rows": len(sample), "rtol": 1e-6, "atol": 1e-8, "status": "passed",
                "regression_max_absolute_error": float(np.max(np.abs(values["regression_base"] + values["regression_values"].sum(axis=1) - values["regression_prediction"]))),
                "class_score_max_absolute_error": float(np.max(np.abs(reconstructed - values["raw_scores"]))),
                "softmax_max_absolute_error": float(np.max(np.abs(_softmax(reconstructed) - values["raw_probabilities"]))),
            }
        (temporary / "verification.json").write_text(json.dumps(verification, indent=2), encoding="utf-8")
        manifest = {str(path.relative_to(temporary)): sha256_file(path) for path in temporary.rglob("*")
                    if path.is_file() and path.name != "provenance.json"}
        (temporary / "artifact_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        _check_deadline(deadline)
        result.put({"status": "complete"})
    except ExplanationTimeout as exc:
        result.put({"status": "timed_out", "reason": str(exc)})
    except Exception as exc:  # noqa: BLE001 - propagate worker failures as explicit evidence.
        result.put({"status": "failed", "reason": f"{type(exc).__name__}: {exc}"})
    finally:
        plt.close("all")

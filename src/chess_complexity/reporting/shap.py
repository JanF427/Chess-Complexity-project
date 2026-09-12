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

from chess_complexity.checkpoints import METADATA_NAME, fingerprint, load_checkpoint
from chess_complexity.config import ProjectConfig
from chess_complexity.modeling.training import TrainingContractError, load_model_run

# This is still before the first figure is created; force avoids a desktop backend
# being selected when the report command runs unattended on Windows.
matplotlib.use("Agg", force=True)


REPORT_VERSION = 1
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
        raise TrainingContractError("SHAP explanation time budget exhausted.")


def _class_labels(raw_cpl: pd.Series, config: ProjectConfig) -> np.ndarray:
    labels = np.full(len(raw_cpl), -1, dtype=int)
    values = raw_cpl.to_numpy(dtype=float)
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
    if list(split.columns) != expected or split.game_id.duplicated().any():
        raise TrainingContractError("Saved model split schema is invalid.")
    if not set(split.game_id).issubset(checkpoint_games):
        raise TrainingContractError("Saved model split contains games outside the checkpoint.")
    if set(split.preassigned_data_split) != {"train", "calibration", "test"}:
        raise TrainingContractError("Saved model split must contain exactly train, calibration, and test partitions.")
    return split.sort_values("game_id").reset_index(drop=True)


def _validate_runs(
    runs: tuple[Path, Path], checkpoint: Path, frame: pd.DataFrame, config: ProjectConfig,
) -> tuple[list[dict[str, Any]], list[str], list[str], pd.DataFrame]:
    checkpoint_meta = _read_json(checkpoint / METADATA_NAME)
    expected_sha = checkpoint_meta.get("checkpoint_sha256")
    if not isinstance(expected_sha, str):
        raise TrainingContractError("Checkpoint metadata has no valid artifact identity.")
    checkpoint_games = set(frame.game_id)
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
        if metadata.get("identities", {}).get("feature_order") != fingerprint({"columns": columns}):
            raise TrainingContractError("Saved model feature-order identity is invalid.")
        split = _run_split(run, checkpoint_games)
        if expected_columns is None:
            expected_columns, expected_classes, expected_split = columns, classes, split
            expected_identity = metadata.get("identities")
        elif (columns != expected_columns or classes != expected_classes
              or not split.equals(expected_split) or metadata.get("identities") != expected_identity):
            raise TrainingContractError("The supplied model runs do not share checkpoint, target, feature order, and split identities.")
        run_data.append({
            "path": run, "name": run.name, "metadata": metadata, "regression": regression,
            "raw_classifier": raw_classifier, "calibrated": calibrated,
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
    candidates = frame.merge(split, on="game_id", how="inner", validate="many_to_one")
    candidates = candidates.loc[candidates.preassigned_data_split == "test"].copy()
    if len(candidates) < size:
        raise TrainingContractError(f"Requested {size} SHAP rows but inner validation has only {len(candidates)} rows.")
    if candidates.duplicated(["game_id", "ply_number"]).any():
        raise TrainingContractError("Explanation candidates have duplicate game/ply identities.")
    selected = np.random.default_rng(seed).choice(len(candidates), size=size, replace=False)
    sample = candidates.iloc[selected].copy()
    sample["observed_class"] = _class_labels(sample.raw_cpl, config)
    return sample.sort_values(["game_id", "ply_number"], kind="stable").reset_index(drop=True)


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
    reconstructed_regression = values["regression_base"] + values["regression_values"].sum(axis=1)
    reconstructed_scores = values["classification_base"] + values["classification_values"].sum(axis=1)
    if (not np.isfinite(np.concatenate([values["regression_values"].ravel(), values["classification_values"].ravel()])).all()
            or not np.allclose(reconstructed_regression, regression_prediction_array, rtol=1e-6, atol=1e-8)
            or not np.allclose(reconstructed_scores, raw_scores_array, rtol=1e-6, atol=1e-8)
            or not np.allclose(_softmax(reconstructed_scores), raw_probabilities_array, rtol=1e-6, atol=1e-8)):
        raise TrainingContractError("TreeSHAP contributions do not reconstruct the saved model outputs.")
    return values | {
        "regression_prediction": regression_prediction_array, "raw_scores": raw_scores_array,
        "raw_probabilities": raw_probabilities_array, "calibrated_probabilities": calibrated_probabilities_array,
    }


def _global_table(values: np.ndarray, features: pd.DataFrame, output: str, model: str) -> pd.DataFrame:
    means = np.mean(np.abs(values), axis=0)
    directions = []
    for index in range(features.shape[1]):
        feature, contribution = features.iloc[:, index], pd.Series(values[:, index])
        if feature.nunique(dropna=True) < 2 or contribution.nunique(dropna=True) < 2:
            directions.append(np.nan)
        else:
            directions.append(feature.corr(contribution, method="spearman"))
    directions = np.asarray(directions)
    table = pd.DataFrame({
        "model": model, "output": output, "feature": features.columns,
        "mean_abs_shap": means, "mean_shap": values.mean(axis=0),
        "feature_shap_spearman": directions,
    }).sort_values("mean_abs_shap", ascending=False, kind="stable").reset_index(drop=True)
    table["rank"] = np.arange(1, len(table) + 1)
    table["direction"] = np.select(
        [table.feature_shap_spearman.isna(), table.feature_shap_spearman >= 0],
        ["direction unavailable (constant values)", "higher feature tends to raise score"],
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


def _local_chart(features: pd.Series, contributions: np.ndarray, title: str, destination: Path) -> None:
    order = np.argsort(np.abs(contributions))[-LOCAL_FEATURES:]
    order = order[np.argsort(contributions[order])]
    labels = features.index.to_numpy()[order]
    colors = np.where(contributions[order] >= 0, "#b2182b", "#2166ac")
    figure, axis = plt.subplots(figsize=(9, 5))
    axis.barh(labels, contributions[order], color=colors)
    axis.axvline(0, color="black", linewidth=.8)
    axis.set(xlabel="SHAP contribution", title=title)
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
        "<style>body{font-family:Arial,sans-serif;margin:2rem;max-width:1400px}table{border-collapse:collapse;margin:1rem 0}th,td{border:1px solid #ccc;padding:.35rem;text-align:left}img{max-width:100%;height:auto}.example{border-top:2px solid #555;margin-top:2rem;padding-top:1rem}.charts{display:flex;gap:1rem;flex-wrap:wrap}.charts img{max-width:48%}</style></head><body>",
        "<h1>T-07 SHAP explanation report</h1>",
        "<p>SHAP values explain raw model outputs: log-CPL for regression and class scores for classification. Calibrated probabilities are displayed for context but are not attributed. Correlated features can share attribution; these results describe model behavior, not causes of human errors.</p>",
        "<h2>Provenance</h2><pre>" + html.escape(json.dumps(metadata, indent=2)) + "</pre>",
        "<h2>Global feature rankings</h2>",
    ]
    for name in chart_names:
        sections.append(f"<img src='charts/{html.escape(name)}' alt='{html.escape(name)}'>")
    sections.extend(["<h2>Complete global rankings</h2>", _html_table(globals_), "<h2>Model comparison</h2>", _html_table(comparison)])
    for index, example in examples.iterrows():
        key = f"example_{index + 1:02d}"
        row_predictions = predictions.loc[(predictions.game_id == example.game_id) & (predictions.ply_number == example.ply_number)]
        sections.extend([
            f"<div class='example'><h2>{key}: {html.escape(str(example.observed_band))} — {html.escape(str(example.example_kind))}</h2>",
            _board_svg(example.pre_fen),
            f"<p>Game {html.escape(str(example.game_id))}, ply {int(example.ply_number)}, move {html.escape(str(example.MoveUCI))}, observed CPL {float(example.raw_cpl):.3f}.</p>",
            _html_table(row_predictions),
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
    model_runs: tuple[Path, Path], checkpoint: Path, config: ProjectConfig, *, sample_size: int = DEFAULT_SAMPLE_SIZE,
    sample_seed: int = DEFAULT_SAMPLE_SEED, time_budget_minutes: float = DEFAULT_TIME_BUDGET_MINUTES,
    worker_threads: int = 12,
) -> Path:
    """Create a self-contained, bounded SHAP report from two comparable saved model runs."""
    if sample_size <= 0 or worker_threads <= 0 or not math.isfinite(time_budget_minutes) or time_budget_minutes <= 0:
        raise TrainingContractError("SHAP sample size, worker threads, and time budget must be positive.")
    started, deadline = time.monotonic(), time.monotonic() + time_budget_minutes * 60
    checkpoint, runs = checkpoint.resolve(), tuple(path.resolve() for path in model_runs)
    root = config.paths.results_dir / "explanations"
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%SZ")
    final = root / f"{stamp}_{uuid.uuid4().hex[:8]}__shap_explanations"
    temporary = Path(tempfile.mkdtemp(prefix=".shap-", dir=root))
    try:
        _check_deadline(deadline)
        frame = load_checkpoint(checkpoint, config)
        run_data, columns, classes, split = _validate_runs(runs, checkpoint, frame, config)
        sample = _sample_rows(frame, split, columns, config, sample_size, sample_seed)
        del frame
        features = sample[columns].copy()
        if (features.apply(pd.to_numeric, errors="coerce").isna() & features.notna()).any().any():
            raise TrainingContractError("Explanation features contain nonnumeric values.")
        features = features.apply(pd.to_numeric, errors="coerce")
        if np.isinf(features.to_numpy(dtype=float)).any():
            raise TrainingContractError("Explanation features contain infinite values.")
        charts = temporary / "charts"
        charts.mkdir()
        all_globals, all_predictions, results = [], [], {}
        with threadpool_limits(limits=worker_threads):
            for model in run_data:
                _check_deadline(deadline)
                values = _explain_model(model, features, deadline)
                results[model["name"]] = values
                np.savez_compressed(temporary / f"{model['name']}_shap_values.npz", **values)
                tables = [_global_table(values["regression_values"], features, "log_cpl", model["name"])]
                for index, name in enumerate(classes):
                    tables.append(_global_table(values["classification_values"][:, :, index], features, name, model["name"]))
                for table in tables:
                    all_globals.append(table)
                    _global_chart(table, charts / f"{model['name']}_{table.output.iloc[0]}.png")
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
        for example_index, example in examples.iterrows():
            source_index = sample.index[(sample.game_id == example.game_id) & (sample.ply_number == example.ply_number)][0]
            for model in run_data:
                values = results[model["name"]]
                safe_name = model["name"].replace(" ", "_")
                key = f"example_{example_index + 1:02d}_{safe_name}"
                _local_chart(features.iloc[source_index], values["regression_values"][source_index], f"{model['name']} — log-CPL", charts / f"{key}_regression.png")
                _local_chart(features.iloc[source_index], values["classification_values"][source_index, :, int(example.observed_class)], f"{model['name']} — {example.observed_band} raw score", charts / f"{key}_{example.observed_band}.png")
        comparison_rows = []
        outputs = ["log_cpl", *classes]
        left, right = run_data[0]["name"], run_data[1]["name"]
        for output in outputs:
            left_table = globals_.loc[(globals_.model == left) & (globals_.output == output)].set_index("feature")
            right_table = globals_.loc[(globals_.model == right) & (globals_.output == output)].set_index("feature")
            top_left, top_right = set(left_table.head(TOP_FEATURES).index), set(right_table.head(TOP_FEATURES).index)
            comparison_rows.append({"output": output, "left_model": left, "right_model": right,
                                    "top_20_overlap": len(top_left & top_right), "top_20_jaccard": len(top_left & top_right) / len(top_left | top_right),
                                    "rank_spearman": left_table["rank"].corr(right_table["rank"], method="spearman")})
        comparison = pd.DataFrame(comparison_rows)
        sample_columns = ["game_id", "ply_number", "pre_fen", "MoveUCI", "raw_cpl", "observed_class", "preassigned_data_split"]
        sample[sample_columns].to_csv(temporary / "sampled_positions.csv", index=False)
        globals_.to_csv(temporary / "global_feature_rankings.csv", index=False)
        comparison.to_csv(temporary / "model_comparison.csv", index=False)
        examples.to_csv(temporary / "local_examples.csv", index=False)
        predictions.to_csv(temporary / "sample_predictions.csv", index=False)
        provenance = {
            "report_version": REPORT_VERSION, "status": "complete", "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "model_runs": [str(path) for path in runs], "checkpoint": str(checkpoint),
            "sample_size": sample_size, "sample_seed": sample_seed, "sample_partition": "inner_validation_test",
            "feature_order": columns, "class_order": classes,
            "shap": {"version": shap.__version__, "model_output": "raw", "feature_perturbation": "tree_path_dependent"},
            "units": {"regression": "log_cpl", "classification": "raw class score"},
            "worker_threads": worker_threads, "elapsed_seconds": time.monotonic() - started,
            "limitations": "Correlated features can share attribution. SHAP explanations describe model behavior and do not establish causes of human mistakes.",
        }
        _write_report(temporary, provenance, globals_, comparison, examples, predictions, classes, sorted(path.name for path in charts.glob("*.png") if path.name.startswith(tuple(model["name"] for model in run_data))))
        (temporary / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
        (temporary / "completion.json").write_text(json.dumps({"status": "complete"}, indent=2), encoding="utf-8")
        temporary.replace(final)
        return final
    except Exception as exc:
        failure = {"status": "failed", "error": f"{type(exc).__name__}: {exc}", "elapsed_seconds": time.monotonic() - started}
        (temporary / "completion.json").write_text(json.dumps(failure, indent=2), encoding="utf-8")
        failed = root / f"{stamp}_{uuid.uuid4().hex[:8]}__shap_explanations_failed"
        temporary.replace(failed)
        raise

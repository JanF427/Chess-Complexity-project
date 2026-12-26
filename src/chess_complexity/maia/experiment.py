"""Fixed-parameter, paired Maia experiment with a supervised wall-clock deadline."""

from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from chess_complexity.checkpoints import fingerprint, sha256_file
from chess_complexity.config import TrainingFeatures
from chess_complexity.maia.extension import (
    extract,
    extract_standalone,
    extraction_settings,
    join_extension,
    load_extension,
    prepare_reference,
    read_json,
    split_digest,
    write_json,
)
from chess_complexity.maia.features import EXTENSION_COLUMNS, KEYS
from chess_complexity.modeling.training import (
    CLASS_COLUMN,
    LOG_TARGET_COLUMN,
    PreparedTraining,
    _run_worker,
    _target_frame,
    train_checkpoint,
)


def _ap(y, p, weights):
    order = np.argsort(-p, kind="stable")
    p, y, w = p[order], y[order], weights[order]
    ends = np.r_[np.flatnonzero(np.diff(p)), len(p) - 1]
    positives = np.cumsum(y * w)[ends]
    totals = np.cumsum(w)[ends]
    if not positives[-1]:
        return float("nan")
    return float(np.sum(np.diff(np.r_[0., positives]) *
                        np.divide(positives, totals, out=np.zeros_like(totals), where=totals > 0))
                 / positives[-1])


def paired_bootstrap(base, candidate, names, *, repeats=500, seed=42):
    """Game-cluster pairs, same multiplicities for both models, percentile 95% CI."""
    base = base.sort_values(KEYS).reset_index(drop=True)
    candidate = candidate.sort_values(KEYS).reset_index(drop=True)
    pd.testing.assert_frame_equal(base[KEYS + [CLASS_COLUMN, LOG_TARGET_COLUMN]],
                                  candidate[KEYS + [CLASS_COLUMN, LOG_TARGET_COLUMN]])
    if repeats < 2:
        raise ValueError("Bootstrap requires at least two repetitions.")
    y = base[CLASS_COLUMN].to_numpy()
    group, games = pd.factorize(base.game_id, sort=True)
    if len(games) < 2:
        raise ValueError("Game bootstrap requires multiple validation games.")
    rng = np.random.default_rng(seed)

    def scores(frame, weight):
        metrics = {"log_cpl_rmse": float(np.sqrt(np.average(
            (frame.predicted_log_cpl.to_numpy() - frame[LOG_TARGET_COLUMN].to_numpy()) ** 2,
            weights=weight)))}
        for kind in ("raw", "calibrated"):
            p = frame[[f"{kind}_probability_{name}" for name in names]].to_numpy()
            metrics[f"{kind}_log_loss"] = float(np.average(
                -np.log(np.clip(p[np.arange(len(y)), y], np.finfo(float).eps, 1)), weights=weight))
            for i, name in enumerate(names):
                target = (y == i).astype(float)
                metrics[f"{kind}_{name}_brier"] = float(np.average((p[:, i] - target) ** 2, weights=weight))
                metrics[f"{kind}_{name}_average_precision"] = _ap(target, p[:, i], weight)
        return metrics

    ones = np.ones(len(base))
    baseline, augmented = scores(base, ones), scores(candidate, ones)
    differences = {name: [] for name in baseline}
    for _ in range(repeats):
        counts = np.bincount(rng.integers(0, len(games), len(games)), minlength=len(games))
        weights = counts[group].astype(float)
        first, second = scores(base, weights), scores(candidate, weights)
        for name, values in differences.items():
            values.append(second[name] - first[name])
    records = []
    for name, values in differences.items():
        valid = np.asarray(values)[np.isfinite(values)]
        low, high = np.quantile(valid, [.025, .975]) if len(valid) else (np.nan, np.nan)
        records.append({"metric": name, "baseline": baseline[name], "candidate": augmented[name],
                        "candidate_minus_baseline": augmented[name] - baseline[name],
                        "ci_95_low": low, "ci_95_high": high, "valid_replicates": len(valid),
                        "requested_replicates": repeats, "game_count": len(games), "seed": seed})
    return pd.DataFrame(records)


def reference_fit_parameters(saved):
    """Separate constructor arguments from the saved fitted-booster diagnostic snapshot."""
    controls = {"objective", "random_state", "n_jobs", "verbosity", "fitted_booster_parameters"}
    return {kind: {k: v for k, v in saved[f"{kind}_parameters"].items() if k not in controls}
            for kind in ("regression", "classification")}


def benchmark(checkpoint, config, extension, output, *, progress=lambda event: None,
              bootstrap_repeats=500):
    if config.training_features != TrainingFeatures():
        raise ValueError("benchmark-maia uses fixed feature groups. Use train for [training_features].")
    identity = read_json(extension / "identity.json")
    baseline = Path(identity["baseline_run"])
    frame, split, saved, parent = prepare_reference(
        checkpoint, config, baseline, Path(identity["outer_split"]), identity["pilot"])
    additional = load_extension(extension, frame, parent)
    augmented = join_extension(frame, additional)
    output.mkdir(parents=True, exist_ok=False)
    parameters = reference_fit_parameters(saved)
    if saved["regression_parameters"]["random_state"] != saved["classification_parameters"]["random_state"]:
        raise ValueError("Reference uses different estimator seeds.")
    config = replace(config, random_seed=saved["regression_parameters"]["random_state"],
                     runtime=replace(config.runtime, worker_threads=saved["runtime"]["worker_threads"]),
                     model=replace(config.model, tuning_enabled=False))
    extension_record = {"path": str(extension.resolve()),
                        "settings": extraction_settings(),
                        "seal_sha256": sha256_file(extension / "completion.json"),
                        "columns": EXTENSION_COLUMNS,
                        "dependency": read_json(extension / "dependency.json")}
    experiment = {"baseline_run": str(baseline.resolve()),
                  "baseline_manifest_sha256": sha256_file(baseline / "artifact_manifest.json"),
                  "pilot": identity["pilot"], "tuning": False, "date_evidence": identity["date_evidence"]}
    write_json(output / "experiment.json", experiment)
    split.to_csv(output / "split_game_ids.csv", index=False)
    runs = {}
    for name, table, columns in (("baseline", frame, parent["predictor_columns"]),
                                  ("candidate", augmented, parent["predictor_columns"] + EXTENSION_COLUMNS)):
        identities = {**saved["identities"], "split": split_digest(split),
                      "feature_order": fingerprint({"columns": columns}), "maia_experiment": experiment}
        # Both arms have a fixed full schema, independent of the reference run's switches.
        identities.pop("training_features", None)
        if name == "candidate":
            identities["feature_extension"] = extension_record
        prepared = PreparedTraining(_target_frame(table, config).merge(
            split, on="game_id", how="left", validate="many_to_one"), columns, identities)
        progress({"phase": "maia_benchmark", "candidate": name})
        runs[name] = train_checkpoint(checkpoint, config, model_family="lightgbm",
            classification_strategy="multiclass", _prepared=prepared,
            regression_parameters=parameters["regression"],
            classification_parameters=parameters["classification"], progress=progress)
        write_json(output / "runs.json", {k: str(v) for k, v in runs.items()})
    predictions = [pd.read_csv(runs[name] / "held_out_predictions.csv") for name in runs]
    comparison = paired_bootstrap(*predictions, saved["class_order"], repeats=bootstrap_repeats,
                                  seed=config.random_seed)
    comparison.to_csv(output / "paired_metrics.csv", index=False)
    timing = []
    for name, run in runs.items():
        metadata = read_json(run / "training_config.json")
        timing.append({"model": name, "features": metadata["feature_count"],
                       **metadata["timings"], "peak_process_bytes": metadata["peak_process_working_set_bytes"]})
    pd.DataFrame(timing).to_csv(output / "timings.csv", index=False)
    (output / "README.md").write_text(
        "# Maia fixed-parameter experiment\n\nPreliminary: source-date overlap with Maia training "
        "cannot be excluded. Only saved inner partitions are used.\n\n"
        "paired_metrics.csv reports candidate minus baseline with paired game-bootstrap "
        "percentile 95% intervals, including unfavorable results. Average precision is better "
        "when higher; Brier, log loss and RMSE are better when lower. Missing-band bootstrap "
        "replicates are excluded from that AP interval and counted explicitly.\n\n"
        "timings.csv reports fitted-run timings and process peak memory; both fits share a "
        "process, so the second peak is cumulative, not isolated model memory. "
        "Each run includes raw/calibrated per-band metrics, calibration curves and a "
        "fresh-process model reload check. No hyperparameter search was performed.\n",
        encoding="utf-8")
    write_json(output / "completion.json", {"status": "complete", "runs": {k: str(v) for k, v in runs.items()}})
    return output


def _workflow_worker(mode, options, deadline, queue):
    from chess_complexity.run_jobs import own_child_processes
    own_child_processes()
    progress = lambda event: queue.put({"progress": event})
    try:
        if mode in {"extract", "pilot", "full"}:
            extract(options["checkpoint"], options["config"], options["baseline"],
                    options["outer_split"], options["extension"], options["weights"],
                    pilot=options.get("pilot", True), batch_size=options.get("batch_size", 128),
                    deadline=deadline, progress=progress)
        if mode == "standalone":
            extract_standalone(options["checkpoint"], options["config"], options["extension"],
                               options["weights"], batch_size=options.get("batch_size", 128),
                               deadline=deadline, progress=progress)
        if mode in {"benchmark", "pilot", "full"}:
            benchmark(options["checkpoint"], options["config"], options["extension"],
                      options["output"], progress=progress,
                      bootstrap_repeats=options.get("bootstrap_repeats", 500))
        queue.put({"status": "complete"})
    except Exception as exc:  # noqa: BLE001 - persist native/third-party worker failures.
        import traceback
        traceback.print_exc()
        queue.put({"status": "failed", "reason": f"{type(exc).__name__}: {exc}"})


def supervised(mode, options, minutes, *, progress=lambda event: None):
    if not np.isfinite(minutes) or minutes <= 0:
        raise ValueError("A positive finite deadline is required.")
    deadline = time.monotonic() + minutes * 60
    outcome = _run_worker(_workflow_worker, (mode, options, deadline), deadline, progress)
    evidence = options["extension"] if mode in {"extract", "full", "standalone"} else options["output"]
    evidence.mkdir(parents=True, exist_ok=True)
    write_json(evidence / "supervision.json", outcome)
    return outcome["status"] == "complete"

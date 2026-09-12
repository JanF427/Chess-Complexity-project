import json
import time
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from chess_complexity.config import load_config
from chess_complexity.modeling.training import (
    CLASS_COLUMN,
    LOG_TARGET_COLUMN,
    SPLIT_COLUMN,
    OneVsRestCalibrator,
    OneVsRestLightGBM,
    PreparedTraining,
    TrainingContractError,
    _normalize_probabilities,
    _resolved_parameters,
    _run_worker,
    benchmark_baselines,
    benchmark_classification_strategies,
    predict_run,
    prepare_classification_strategy_training,
    train_checkpoint,
)
from chess_complexity.paths import ProjectPaths
from chess_complexity.run_jobs import JobState, execute_job, start


def _features() -> pd.DataFrame:
    classes = np.repeat(np.arange(5), 12)
    return pd.DataFrame({"a": classes + np.arange(len(classes)) / 100, "b": classes % 2})


def test_one_vs_rest_returns_independent_and_normalized_columns():
    base = load_config()
    config = replace(base, runtime=replace(base.runtime, worker_threads=1))
    features = _features()
    targets = np.repeat(np.arange(5), 12)
    classifier = OneVsRestLightGBM(config).fit(features, targets)
    with patch("lightgbm.LGBMClassifier.fit", side_effect=AssertionError("Base estimator refitted")):
        calibrated = OneVsRestCalibrator(classifier).fit(features, targets)
    for model in (classifier, calibrated):
        independent = model.predict_independent_proba(features.iloc[:4])
        normalized = model.predict_proba(features.iloc[:4])
        assert independent.shape == normalized.shape == (4, 5)
        assert np.isfinite(independent).all()
        assert np.allclose(normalized.sum(axis=1), 1.0)
        with pytest.raises(TrainingContractError, match="order"):
            model.predict_proba(features.iloc[:, ::-1])
    parameters = _resolved_parameters(classifier)
    assert len(parameters["binary_estimators"]) == 5
    assert parameters["binary_estimators"][0]["objective"] == "binary"
    assert "fitted_booster_parameters" in parameters["binary_estimators"][0]


@pytest.mark.parametrize("values", [np.zeros((1, 5)), np.full((1, 5), np.nan), np.ones((1, 4))])
def test_probability_normalization_rejects_invalid_values(values):
    with pytest.raises(TrainingContractError):
        _normalize_probabilities(values)


def test_one_vs_rest_rejects_absent_binary_class():
    features = _features().iloc[:12]
    base = load_config()
    config = replace(base, runtime=replace(base.runtime, worker_threads=1))
    with pytest.raises(TrainingContractError, match="lacks both classes"):
        OneVsRestLightGBM(config).fit(features, np.zeros(len(features), dtype=int))


def test_inner_strategy_split_is_game_disjoint_and_excludes_outer_holdouts():
    base = load_config()
    config = replace(base, sample_games=16, split=replace(base.split, train_games=12, calibration_games=2, test_games=2))
    rows = []
    for game in range(16):
        outer = "train" if game < 12 else ("calibration" if game < 14 else "test")
        for label in range(5):
            rows.append({"game_id": game, "source_game_id": str(game), "a": float(label),
                         "raw_cpl": float(label), CLASS_COLUMN: label, LOG_TARGET_COLUMN: float(label),
                         SPLIT_COLUMN: outer})
    outer = PreparedTraining(
        pd.DataFrame(rows), ["a"],
        {"checkpoint": {"sha256": "checkpoint"}, "feature_order": "features", "target": "target", "split": "outer"},
    )
    with patch("chess_complexity.modeling.training.prepare_training", return_value=outer) as prepare:
        prepared, outer_games = prepare_classification_strategy_training(
            Path("unused"), config, Path("unused.csv"), inner_counts=(8, 2, 2),
        )
    assert prepare.call_args.kwargs["require_classes"] is False
    assignment = prepared.frame[["game_id", SPLIT_COLUMN]].drop_duplicates()
    assert assignment.groupby("game_id")[SPLIT_COLUMN].nunique().max() == 1
    assert set(assignment["game_id"]) == set(range(12))
    assert outer_games.loc[outer_games[SPLIT_COLUMN] != "train", "game_id"].isin(assignment["game_id"]).sum() == 0


def test_one_vs_rest_artifact_reloads_in_a_fresh_process(tmp_path):
    base = load_config()
    config = replace(
        base, runtime=replace(base.runtime, worker_threads=1),
        paths=ProjectPaths(tmp_path, tmp_path / "source.csv", tmp_path / "results", tmp_path / "models", tmp_path / "fens", tmp_path / "logs"),
    )
    rows = []
    for split in ("train", "calibration", "test"):
        for game in range(5):
            for label in range(5):
                rows.append({"game_id": f"{split}-{game}", "source_game_id": f"{split}-{game}",
                             "ply_number": label, "raw_cpl": float(label), LOG_TARGET_COLUMN: float(label),
                             CLASS_COLUMN: label, SPLIT_COLUMN: split, "a": float(label), "b": float(game)})
    prepared = PreparedTraining(
        pd.DataFrame(rows), ["a", "b"],
        {"checkpoint": {"path": str(tmp_path), "sha256": "test", "extraction_fingerprint": "test"},
         "feature_order": "features", "target": "target", "split": "inner", "outer_split": "outer"},
    )
    prepared.identities["strategy_screening"] = {"inner_seed": 44}
    events = []
    run = train_checkpoint(tmp_path, config, model_family="lightgbm", classification_strategy="one-vs-rest",
                           _prepared=prepared, progress=events.append)
    prediction, probabilities = predict_run(run, prepared.frame.loc[:, ["a", "b"]].iloc[:3])
    assert prediction.shape == (3,)
    assert np.allclose(probabilities.sum(axis=1), 1.0)
    assert (run / "classification_band_metrics_raw_independent.csv").is_file()
    expected = json.loads((run / "reload_expected.json").read_text())
    assert {"raw_probabilities", "raw_independent", "calibrated_independent"}.issubset(expected)
    metadata = json.loads((run / "training_config.json").read_text())
    assert metadata["fresh_process_reload"]["status"] == "passed"
    assert metadata["split"] == {"train_games": 5, "calibration_games": 5, "test_games": 5, "random_seed": 44}
    assert metadata["evaluation_partition"] == "inner_validation"
    assert {event["phase"] for event in events} >= {"classification_fit", "calibration_fit", "evaluation", "verification"}
    for phase in ("classification_fit", "calibration_fit"):
        assert [event["binary_class"] for event in events if event["phase"] == phase and "binary_class" in event] == list(range(5))


@pytest.mark.parametrize("targets", [np.array([0, 1, 2, 3, 4, 5]),
                                     np.array([0, 1, 2, 3, 4, np.nan]),
                                     np.array([0, 1, 2, 3, 4, 1.5]), np.arange(5), np.arange(6).reshape(6, 1)])
def test_ovr_rejects_invalid_labels_before_any_fit(targets):
    with patch("chess_complexity.modeling.training._lightgbm_binary_estimator") as build:
        with pytest.raises(TrainingContractError, match="valid class label"):
            OneVsRestLightGBM(load_config()).fit(_features().iloc[:6], targets)
        build.assert_not_called()


@pytest.mark.parametrize("missing", ["checkpoint", "outer_split_file"])
def test_strategy_launcher_rejects_missing_inputs_before_launch_or_extraction(tmp_path, missing):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    split = tmp_path / "outer.csv"
    split.write_text("unused")
    inputs = {"checkpoint": checkpoint, "outer_split_file": split}
    inputs[missing] = None
    with patch("subprocess.Popen") as launch, patch("chess_complexity.checkpoints.create_checkpoint") as extract:
        with pytest.raises(ValueError, match="requires an exact checkpoint"):
            start(Path("unused"), workers=1, minutes=1, mode="classification-strategy-benchmark", **inputs)
        with pytest.raises(ValueError, match="requires an exact checkpoint"):
            execute_job(tmp_path, {"mode": "classification-strategy-benchmark", **inputs}, JobState(tmp_path))
        launch.assert_not_called()
        extract.assert_not_called()


def _large_result_worker(result):
    result.put({"progress": {"phase": "classification_fit", "binary_class": 3}})
    result.put({"status": "complete", "payload": "x" * 1_000_000})


def test_worker_drains_large_results_and_relays_progress():
    events = []
    outcome = _run_worker(_large_result_worker, (), time.monotonic() + 20, progress=events.append)
    assert outcome["status"] == "complete"
    assert len(outcome["payload"]) == 1_000_000
    assert events == [{"phase": "classification_fit", "binary_class": 3}]


@pytest.mark.parametrize("strategy_suite", [False, True])
def test_missing_curve_does_not_leave_completed_or_partial_comparison(tmp_path, strategy_suite):
    config = load_config()
    config = replace(config, paths=ProjectPaths(tmp_path, tmp_path / "source.csv", tmp_path / "results", tmp_path / "models", tmp_path / "fens", tmp_path / "logs"))
    identities = {"checkpoint": {"sha256": "cp"}, "split": "inner", "outer_split": "outer",
                  "feature_order": "features", "target": "target"}
    run = tmp_path / "run"
    run.mkdir()
    metadata = {"identities": identities, "timings": {}, "warnings": [], "model_size_bytes": {},
                "feature_row_prediction_latency": {"classification_median_ms": 1, "classification_p95_ms": 2}}
    (run / "training_config.json").write_text(json.dumps(metadata))
    metrics = {"log_loss": 1, "accuracy": .5, "macro_f1": .2}
    (run / "classification_metrics.json").write_text(json.dumps({"raw": metrics, "calibrated": metrics}))
    (run / "regression_metrics.json").write_text("{}")
    for filename in ("classification_band_metrics.csv", "classification_band_metrics_calibrated.csv"):
        (run / filename).write_text("band,average_precision\naccurate,0.5\n")
    outcome = {"status": "complete", "run": str(run), "worker_elapsed_seconds": 1,
               "peak_process_working_set_bytes": 1}
    outcomes = [{"status": "complete", "identities": identities}, outcome]
    if strategy_suite:
        outcomes.append({"status": "timed_out", "reason": "test deadline"})
    with patch("chess_complexity.modeling.training._run_worker", side_effect=outcomes):
        if strategy_suite:
            suite, complete = benchmark_classification_strategies(tmp_path, config, outer_split_file=tmp_path / "split")
            prefix = "classification_strategy"
        else:
            suite, complete = benchmark_baselines(tmp_path, config, families=("dummy",))
            prefix = "baseline"
    assert not complete
    records = pd.read_csv(suite / f"{prefix}_comparison.csv")
    assert records["status"].tolist() == (["failed", "timed_out"] if strategy_suite else ["failed"])
    assert not (suite / f"{prefix}_band_comparison.csv").read_text().strip()


def test_strategy_preparation_deadline_leaves_both_unstarted(tmp_path):
    config = load_config()
    config = replace(config, paths=ProjectPaths(tmp_path, tmp_path / "source.csv", tmp_path / "results", tmp_path / "models", tmp_path / "fens", tmp_path / "logs"))
    with patch("chess_complexity.modeling.training._run_worker", return_value={"status": "timed_out"}) as worker:
        suite, complete = benchmark_classification_strategies(tmp_path, config, outer_split_file=tmp_path / "split")
    assert not complete
    assert worker.call_count == 1
    assert pd.read_csv(suite / "classification_strategy_comparison.csv")["status"].tolist() == ["unstarted", "unstarted"]

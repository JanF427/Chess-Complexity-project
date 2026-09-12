"""Failure-path regressions from the follow-up model audit."""

import json
from dataclasses import replace
from queue import Queue
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from chess_complexity.config import load_config
from chess_complexity.modeling import training


@pytest.mark.parametrize("column", ["game_id", "source_game_id"])
@pytest.mark.parametrize("missing", [None, "", "  "])
def test_split_identity_must_be_present(column, missing):
    base = load_config()
    config = replace(base, split=replace(base.split, train_games=1, calibration_games=1,
                                        test_games=1))
    frame = pd.DataFrame({"game_id": [1, 2, 3], "source_game_id": ["a", "b", "c"]})
    frame[column] = frame[column].astype(object)
    frame.loc[0, column] = missing
    with pytest.raises(training.TrainingContractError, match="missing or blank"):
        training.assign_splits(frame, config)


def test_baseline_worker_keeps_multiclass_contract(tmp_path):
    base = load_config()
    config = replace(base, model=replace(base.model, classification_strategy="one-vs-rest"))
    result = Queue()
    with (
        patch("chess_complexity.run_jobs.own_child_processes"),
        patch.object(training.joblib, "load", return_value=object()),
        patch.object(training, "train_checkpoint", return_value=tmp_path / "run") as train,
    ):
        training._baseline_worker(tmp_path, config, tmp_path / "prepared.joblib", "dummy", result)
    assert result.get()["status"] == "complete"
    assert train.call_args.kwargs["classification_strategy"] == "multiclass"


@pytest.mark.parametrize("change", ["class_order", "target_order", "feature_count"])
def test_reload_rejects_inconsistent_metadata_before_deserialization(tmp_path, change):
    columns, classes = ["feature"], list("abcde")
    metadata = {
        "class_order": classes, "feature_count": 1,
        "target": {"bands": [{"name": name} for name in classes]},
        "identities": {"feature_order": training.fingerprint({"columns": columns})},
    }
    if change == "class_order":
        metadata["class_order"] = classes[::-1]
    elif change == "target_order":
        metadata["target"]["bands"].reverse()
    elif change == "feature_count":
        metadata["feature_count"] = 2
    (tmp_path / "completion.json").write_text(json.dumps({"status": "complete"}))
    (tmp_path / "training_config.json").write_text(json.dumps(metadata))
    (tmp_path / "class_order.json").write_text(json.dumps(classes))
    pd.DataFrame({"column": columns}).to_csv(tmp_path / "feature_columns.csv", index=False)
    for name in ("regression_model", "classification_raw_model", "classification_calibrated_model"):
        (tmp_path / f"{name}.joblib").write_bytes(b"not needed: validation must precede loading")
    (tmp_path / "artifact_manifest.json").write_text(json.dumps(training._artifact_manifest(tmp_path)))
    model = SimpleNamespace(feature_names_in_=columns, classes_=np.arange(5))
    with (
        patch.object(training.joblib, "load", return_value=model) as deserialize,
        pytest.raises(training.TrainingContractError, match="metadata"),
    ):
        training.load_model_run(tmp_path)
    deserialize.assert_not_called()


def test_classifier_calibration_rejects_missing_band():
    features = pd.DataFrame({"a": range(5)})
    classifier = training.DummyClassifier().fit(features, np.arange(5))
    with pytest.raises(training.TrainingContractError, match="classes"):
        training.calibrate_classifier(classifier, features, np.zeros(5, dtype=int))


@pytest.mark.parametrize("status", ["failed", "timed_out", "unstarted"])
def test_tuning_with_no_successful_trials_preserves_failure(tmp_path, status):
    from chess_complexity.modeling import tuning

    outcome = {"status": status, "reason": "synthetic worker failure"}
    with patch.object(tuning, "_run_worker", return_value=outcome):
        result = tuning._search_objective(
            tmp_path, tmp_path / "prepared.joblib", tmp_path / "folds.csv", load_config(),
            "regression", 1, 1, None, max_trials=1,
        )
    table, selected = result[:2]
    assert selected is None
    assert table["status"].tolist() == [status]
    assert table["reason"].tolist() == ["synthetic worker failure"]

"""Small contracts for bounded, reproducible SHAP report inputs."""

import json
import time
from dataclasses import asdict, replace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from chess_complexity.checkpoints import METADATA_NAME, fingerprint
from chess_complexity.config import load_config
from chess_complexity.modeling.training import TrainingContractError
from chess_complexity.reporting.shap import (
    _check_deadline,
    _class_labels,
    _sample_rows,
    _select_examples,
    _softmax,
    _validate_runs,
)


def _config():
    base = load_config("configs/default_original.toml")
    return replace(base, split=replace(base.split, train_games=3, calibration_games=1, test_games=1))


def _frame():
    rows = []
    cpl = [.1, .5, 1.5, 3.0, 6.0]
    for game in range(5):
        for ply, value in enumerate(cpl):
            rows.append({"game_id": game, "ply_number": ply, "raw_cpl": value,
                         "pre_fen": "8/8/8/8/8/8/8/K6k w - - 0 1", "MoveUCI": "a1a2",
                         "feature_a": float(game), "feature_b": np.nan})
    return pd.DataFrame(rows)


def test_sample_is_reproducible_and_restricted_to_inner_validation():
    frame = _frame()
    split = pd.DataFrame({"game_id": range(5), "preassigned_data_split": ["train", "train", "train", "calibration", "test"]})
    first = _sample_rows(frame, split, ["feature_a", "feature_b"], _config(), 5, 46)
    second = _sample_rows(frame, split, ["feature_a", "feature_b"], _config(), 5, 46)
    assert first[["game_id", "ply_number"]].equals(second[["game_id", "ply_number"]])
    assert set(first.game_id) == {4}
    assert first.observed_class.tolist() == list(range(5))


def test_sample_rejects_missing_feature_or_insufficient_validation_rows():
    frame = _frame()
    split = pd.DataFrame({"game_id": range(5), "preassigned_data_split": ["train"] * 4 + ["test"]})
    with pytest.raises(TrainingContractError, match="missing explanation fields"):
        _sample_rows(frame, split, ["missing"], _config(), 1, 46)
    with pytest.raises(TrainingContractError, match="inner validation"):
        _sample_rows(frame, split, ["feature_a"], _config(), 6, 46)


def test_local_examples_cover_each_band_and_are_distinct():
    rows = []
    for label, cpl in enumerate([.1, .5, 1.5, 3., 6.]):
        for position in range(3):
            rows.append({"game_id": label, "ply_number": position, "raw_cpl": cpl + position / 100,
                         "observed_class": label, "pre_fen": "", "MoveUCI": "a1a2"})
    examples = _select_examples(pd.DataFrame(rows), np.arange(15, dtype=float), list("abcde"))
    assert len(examples) == 10
    assert examples[["game_id", "ply_number"]].drop_duplicates().shape[0] == 10
    assert examples.observed_band.value_counts().to_dict() == {name: 2 for name in "abcde"}


def test_softmax_is_bounded_and_normalized():
    probabilities = _softmax(np.array([[1., 2., 3.], [-2., -2., -2.]]))
    assert np.allclose(probabilities.sum(axis=1), 1)
    assert (probabilities > 0).all()


def test_class_order_matches_the_five_configured_bands():
    labels = _class_labels(pd.Series([.0, .3, 1.0, 2.0, 5.0]), _config())
    assert labels.tolist() == [0, 1, 2, 3, 4]


def test_run_metadata_mismatch_is_rejected(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    columns, classes = ["feature_a"], ["accurate", "inaccuracy", "mistake", "blunder", "severe_blunder"]
    metadata = {
        "model_family": "lightgbm", "classification_strategy": "multiclass", "evaluation_partition": "inner_validation",
        "checkpoint": {"sha256": "checkpoint-id"},
        "identities": {"target": fingerprint(asdict(_config().targets)), "feature_order": fingerprint({"columns": columns})},
    }
    (checkpoint / METADATA_NAME).write_text(json.dumps({"checkpoint_sha256": "checkpoint-id", "predictor_columns": columns}))
    metadata["target"] = asdict(_config().targets)
    metadata["identities"]["checkpoint"] = metadata["checkpoint"]
    from chess_complexity.modeling.training import assign_splits
    frame = pd.DataFrame({"game_id": range(5), "source_game_id": [str(i) for i in range(5)]})
    outer = assign_splits(frame, _config())[["game_id", "preassigned_data_split"]].sort_values("game_id")
    inner = pd.DataFrame({"game_id": sorted(outer.loc[outer.preassigned_data_split == "train", "game_id"]),
                          "preassigned_data_split": ["train", "calibration", "test"]})
    metadata["identities"]["outer_split"] = fingerprint({"games": outer.to_dict("records")})
    metadata["identities"]["split"] = fingerprint({"games": inner.to_dict("records")})
    runs = []
    for name in ("cfo", "random"):
        run = tmp_path / name
        run.mkdir()
        (run / "training_config.json").write_text(json.dumps(metadata))
        inner.to_csv(run / "split_game_ids.csv", index=False)
        runs.append(run)
    bad = json.loads((runs[1] / "training_config.json").read_text())
    bad["identities"]["feature_order"] = "mismatch"
    (runs[1] / "training_config.json").write_text(json.dumps(bad))
    with (patch("chess_complexity.reporting.shap.load_model_run", return_value=(object(), object(), object(), columns, classes)),
          pytest.raises(TrainingContractError, match="feature-order identity")):
        _validate_runs((runs[0], runs[1]), checkpoint, frame, _config())


def test_expired_deadline_is_rejected_before_work():
    with pytest.raises(TrainingContractError, match="time budget"):
        _check_deadline(time.monotonic() - .001)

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
    predict_run,
    prepare_classification_strategy_training,
    train_checkpoint,
)
from chess_complexity.paths import ProjectPaths


def _features() -> pd.DataFrame:
    classes = np.repeat(np.arange(5), 12)
    return pd.DataFrame({"a": classes + np.arange(len(classes)) / 100, "b": classes % 2})


def test_one_vs_rest_returns_independent_and_normalized_columns():
    base = load_config()
    config = replace(base, runtime=replace(base.runtime, worker_threads=1))
    features = _features()
    targets = np.repeat(np.arange(5), 12)
    classifier = OneVsRestLightGBM(config).fit(features, targets)
    calibrated = OneVsRestCalibrator(classifier).fit(features, targets)
    for model in (classifier, calibrated):
        independent = model.predict_independent_proba(features.iloc[:4])
        normalized = model.predict_proba(features.iloc[:4])
        assert independent.shape == normalized.shape == (4, 5)
        assert np.isfinite(independent).all()
        assert np.allclose(normalized.sum(axis=1), 1.0)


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
    with patch("chess_complexity.modeling.training.prepare_training", return_value=outer):
        prepared, outer_games = prepare_classification_strategy_training(
            Path("unused"), config, Path("unused.csv"), inner_counts=(8, 2, 2),
        )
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
    run = train_checkpoint(tmp_path, config, model_family="lightgbm", classification_strategy="one-vs-rest", _prepared=prepared)
    prediction, probabilities = predict_run(run, prepared.frame.loc[:, ["a", "b"]].iloc[:3])
    assert prediction.shape == (3,)
    assert np.allclose(probabilities.sum(axis=1), 1.0)
    assert (run / "classification_band_metrics_raw_independent.csv").is_file()

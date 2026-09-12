"""T-05 tuning contracts use only synthetic, disposable feature data."""

import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, ClassVar
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
import pytest

from chess_complexity.config import load_config
from chess_complexity.modeling.training import (
    CLASS_COLUMN,
    LOG_TARGET_COLUMN,
    SPLIT_COLUMN,
    PreparedTraining,
    TrainingContractError,
    _run_worker,
)
from chess_complexity.modeling.tuning import (
    FIXED_PARAMETERS,
    INNER_COUNTS,
    _search_objective,
    _trial_worker,
    assign_tuning_folds,
    prepare_t05_training,
)
from chess_complexity.paths import ProjectPaths


def _prepared() -> PreparedTraining:
    rows = []
    for split, games in (("train", 9), ("calibration", 3), ("test", 3)):
        for game in range(games):
            for label in range(5):
                rows.append({"game_id": f"{split}-{game}", "source_game_id": f"{split}-{game}",
                             "ply_number": label, "raw_cpl": float(label), LOG_TARGET_COLUMN: float(label),
                             CLASS_COLUMN: label, SPLIT_COLUMN: split, "a": float(label), "b": float(game)})
    return PreparedTraining(pd.DataFrame(rows), ["a", "b"], {
        "checkpoint": {"sha256": "checkpoint"}, "feature_order": "features", "target": "target",
        "split": "outer", "outer_split": "outer", "t05": {"fold_seed": 45},
    })


def test_t05_fold_assignment_is_balanced_and_game_disjoint():
    prepared = _prepared()
    folds = assign_tuning_folds(prepared)
    assert folds["game_id"].nunique() == 9
    assert folds["fold"].value_counts().tolist() == [3, 3, 3]
    assert not set(folds["game_id"]).intersection(
        prepared.frame.loc[prepared.frame[SPLIT_COLUMN] != "train", "game_id"]
    )


def test_t05_trial_requires_all_folds_and_never_uses_holdouts(tmp_path):
    config = replace(load_config(), runtime=replace(load_config().runtime, worker_threads=1))
    prepared = _prepared()
    prepared_file, folds_file = tmp_path / "prepared.joblib", tmp_path / "folds.csv"
    joblib.dump(prepared, prepared_file)
    assign_tuning_folds(prepared).to_csv(folds_file, index=False)
    outcome = _run_worker(
        _trial_worker, (prepared_file, folds_file, config, "classification", FIXED_PARAMETERS),
        time.monotonic() + 30,
    )
    assert outcome["status"] == "complete"
    assert outcome["folds_completed"] == [0, 1, 2]
    assert np.isfinite(outcome["objective"])


def test_t05_inner_split_rejects_outer_holdout_or_wrong_counts(tmp_path):
    base = load_config()
    outer_rows = []
    for game in range(sum(INNER_COUNTS.values()) + 2):
        outer_rows.append({"game_id": game, SPLIT_COLUMN: "train" if game < sum(INNER_COUNTS.values()) else "test"})
    outer = PreparedTraining(pd.DataFrame(outer_rows), ["a"], {
        "checkpoint": {"sha256": "checkpoint"}, "feature_order": "features", "target": "target", "split": "outer",
    })
    split = pd.DataFrame({"game_id": range(sum(INNER_COUNTS.values())),
                          SPLIT_COLUMN: np.repeat(list(INNER_COUNTS), list(INNER_COUNTS.values()))})
    split.loc[0, "game_id"] = sum(INNER_COUNTS.values())
    split_file = tmp_path / "inner.csv"
    split.to_csv(split_file, index=False)
    with patch("chess_complexity.modeling.tuning.prepare_training", return_value=outer), \
         pytest.raises(TrainingContractError, match="outer training games"):
        prepare_t05_training(Path("checkpoint"), base, Path("outer.csv"), split_file)


def test_incomplete_trials_are_not_selected(tmp_path):
    config = replace(load_config(), runtime=replace(load_config().runtime, worker_threads=1))
    prepared_file, folds_file = tmp_path / "prepared.joblib", tmp_path / "folds.csv"
    joblib.dump(_prepared(), prepared_file)
    assign_tuning_folds(_prepared()).to_csv(folds_file, index=False)
    outcomes = [
        {"status": "complete", "objective": 0.6, "folds_completed": [0, 1], "worker_elapsed_seconds": 1},
        {"status": "complete", "objective": 0.7, "folds_completed": [0, 1, 2], "worker_elapsed_seconds": 1},
    ]
    with patch("chess_complexity.modeling.tuning._run_worker", side_effect=outcomes):
        table, selected, summary = _search_objective(
            tmp_path, prepared_file, folds_file, config, "regression", 1, 1, None, max_trials=2,
        )
    assert len(table) == 2
    assert selected is not None
    assert selected != FIXED_PARAMETERS
    assert summary["unique_completed_trials"] == 1


class _Suggestions:
    instances: ClassVar[list[Any]] = []
    suggestions: ClassVar[list[Any]] = []

    def __init__(self, **_kwargs):
        self.completed = []
        self.index = 0
        self.__class__.instances.append(self)

    def suggest(self, _trial_id):
        value = self.__class__.suggestions[self.index]
        self.index += 1
        return value

    def on_trial_complete(self, trial_id, result=None, error=False):
        self.completed.append((trial_id, result, error))


def test_t05_recovers_after_empty_cfo_suggestion(tmp_path):
    config = replace(load_config(), runtime=replace(load_config().runtime, worker_threads=1))
    prepared_file, folds_file = tmp_path / "prepared.joblib", tmp_path / "folds.csv"
    joblib.dump(_prepared(), prepared_file)
    assign_tuning_folds(_prepared()).to_csv(folds_file, index=False)
    second = {**FIXED_PARAMETERS, "n_estimators": 150}
    _Suggestions.instances, _Suggestions.suggestions = [], [FIXED_PARAMETERS, None, second]
    outcomes = [
        {"status": "complete", "objective": 0.6, "folds_completed": [0, 1, 2], "worker_elapsed_seconds": 1},
        {"status": "complete", "objective": 0.5, "folds_completed": [0, 1, 2], "worker_elapsed_seconds": 1},
    ]
    with patch("chess_complexity.modeling.tuning.CFO", _Suggestions), patch(
        "chess_complexity.modeling.tuning._run_worker", side_effect=outcomes,
    ) as worker:
        table, selected, summary = _search_objective(
            tmp_path, prepared_file, folds_file, config, "regression", 1, 1, None, max_trials=3,
        )
    assert len(table) == 2
    assert worker.call_count == 2
    assert selected["n_estimators"] == 150
    assert summary["proposals"] == 3
    assert _Suggestions.instances[0].completed[0][0] == "0"


def test_t05_reuses_duplicate_suggestions_without_refitting(tmp_path):
    config = replace(load_config(), runtime=replace(load_config().runtime, worker_threads=1))
    prepared_file, folds_file = tmp_path / "prepared.joblib", tmp_path / "folds.csv"
    joblib.dump(_prepared(), prepared_file)
    assign_tuning_folds(_prepared()).to_csv(folds_file, index=False)
    second = {**FIXED_PARAMETERS, "n_estimators": 150}
    _Suggestions.instances, _Suggestions.suggestions = [], [FIXED_PARAMETERS, FIXED_PARAMETERS, second]
    outcomes = [
        {"status": "complete", "objective": 0.6, "folds_completed": [0, 1, 2], "worker_elapsed_seconds": 1},
        {"status": "complete", "objective": 0.5, "folds_completed": [0, 1, 2], "worker_elapsed_seconds": 1},
    ]
    with patch("chess_complexity.modeling.tuning.CFO", _Suggestions), patch(
        "chess_complexity.modeling.tuning._run_worker", side_effect=outcomes,
    ) as worker:
        table, selected, _ = _search_objective(
            tmp_path, prepared_file, folds_file, config, "regression", 1, 1, None, max_trials=3,
        )
    assert worker.call_count == 2
    assert (table["status"] == "reused").sum() == 1
    assert selected["n_estimators"] == 150


def test_tuned_parameters_are_preserved_in_saved_run(tmp_path):
    from chess_complexity.modeling.training import train_checkpoint

    base = load_config()
    config = replace(base, runtime=replace(base.runtime, worker_threads=1),
                     paths=ProjectPaths(tmp_path, tmp_path / "source.csv", tmp_path / "results", tmp_path / "models",
                                        tmp_path / "fens", tmp_path / "logs"))
    prepared = _prepared()
    run = train_checkpoint(tmp_path, config, model_family="lightgbm", _prepared=prepared,
                           regression_parameters={"n_estimators": 55, "reg_alpha": 1.5},
                           classification_parameters={"n_estimators": 56, "reg_lambda": 2.5},
                           tuning_metadata={"engine": "flaml-cfo"})
    metadata = json.loads((run / "training_config.json").read_text())
    assert metadata["tuning_enabled"]
    assert metadata["regression_parameters"]["n_estimators"] == 55
    assert metadata["classification_parameters"]["n_estimators"] == 56
    assert metadata["fresh_process_reload"]["status"] == "passed"
    assert metadata["evaluation_partition"] == "inner_validation"

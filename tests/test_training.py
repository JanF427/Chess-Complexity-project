import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from chess_complexity.config import TrainingFeatures, load_config
from chess_complexity.modeling.training import (
    CLASS_COLUMN,
    LOG_TARGET_COLUMN,
    TrainingContractError,
    _target_frame,
    assign_splits,
    select_predictors,
)
from chess_complexity.paths import find_project_root


class TrainingContractTests(unittest.TestCase):
    def test_training_switches_require_available_nonempty_inputs(self):
        groups = {"fen": ["material"], "clock": [], "eval": []}
        for key in ("use_maia", "use_ratings", "use_clock", "use_stockfish"):
            with self.subTest(key=key), self.assertRaisesRegex(TrainingContractError, key):
                select_predictors(groups, TrainingFeatures(**{key: True}), has_extension=False)
        with self.assertRaisesRegex(TrainingContractError, "at least one"):
            select_predictors(groups, TrainingFeatures(use_fen=False), has_extension=False)

    def test_base_clock_and_evaluations_are_independently_selectable(self):
        groups = {"fen": ["material"], "clock": ["time"], "eval": ["gap"]}
        for settings, expected in (
            (TrainingFeatures(), ["material", "time", "gap"]),
            (TrainingFeatures(use_stockfish=False), ["material", "time"]),
            (TrainingFeatures(use_clock=False, use_fen=False), ["gap"]),
        ):
            base, extra, _ = select_predictors(groups, settings, has_extension=False)
            self.assertEqual(base, expected)
            self.assertEqual(extra, [])
        with self.assertRaisesRegex(TrainingContractError, "already contains clock"):
            select_predictors(groups, TrainingFeatures(), has_extension=True)

    @classmethod
    def setUpClass(cls):
        root = find_project_root(Path(__file__))
        base = load_config("configs/default_original.toml", project_root=root)
        cls.config = replace(
            base,
            sample_games=5,
            split=replace(base.split, train_games=3, calibration_games=1, test_games=1),
        )

    def test_targets_keep_boundaries_and_clip_only_regression(self):
        frame = pd.DataFrame({"raw_cpl": [-1.0, 0.0, 0.299, 0.3, 1.0, 2.0, 5.0, 11.0]})
        actual = _target_frame(frame, self.config)
        self.assertEqual(actual[CLASS_COLUMN].tolist(), [0, 0, 0, 1, 2, 3, 4, 4])
        self.assertEqual(actual[LOG_TARGET_COLUMN].iloc[0], 0.0)
        self.assertEqual(actual[LOG_TARGET_COLUMN].iloc[-1], np.log1p(10.0))

    def test_nonfinite_target_is_rejected(self):
        with self.assertRaisesRegex(TrainingContractError, "nonfinite"):
            _target_frame(pd.DataFrame({"raw_cpl": [np.inf]}), self.config)

    def test_splits_are_deterministic_and_game_disjoint(self):
        frame = pd.DataFrame({
            "game_id": [1, 1, 2, 2, 3, 3, 4, 4, 5, 5],
            "source_game_id": ["a", "a", "b", "b", "c", "c", "d", "d", "e", "e"],
        })
        first = assign_splits(frame, self.config)
        second = assign_splits(frame, self.config)
        self.assertEqual(first["preassigned_data_split"].tolist(), second["preassigned_data_split"].tolist())
        self.assertEqual(first.groupby("game_id")["preassigned_data_split"].nunique().max(), 1)

    def test_split_reuse_must_cover_exact_games(self):
        frame = pd.DataFrame({"game_id": [1, 2, 3, 4, 5], "source_game_id": list("abcde")})
        with TemporaryDirectory() as temp:
            path = Path(temp) / "bad.csv"
            pd.DataFrame({"game_id": [1, 2, 3, 4], "preassigned_data_split": ["train"] * 3 + ["test"]}).to_csv(path, index=False)
            with self.assertRaisesRegex(TrainingContractError, "exactly once"):
                assign_splits(frame, self.config, path)

    def test_source_identity_alias_is_rejected(self):
        frame = pd.DataFrame({"game_id": [1, 2, 3, 4, 5], "source_game_id": ["a", "a", "c", "d", "e"]})
        with self.assertRaisesRegex(TrainingContractError, "more than one"):
            assign_splits(frame, self.config)

    def test_game_identity_source_alias_is_rejected(self):
        frame = pd.DataFrame({"game_id": [1, 1, 2, 3, 4, 5], "source_game_id": ["a", "b", "c", "d", "e", "f"]})
        with self.assertRaisesRegex(TrainingContractError, "more than one"):
            assign_splits(frame, self.config)

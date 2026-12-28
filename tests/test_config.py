import unittest
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from chess_complexity.config import ConfigError, TrainingFeatures, load_config
from chess_complexity.paths import find_project_root


class DefaultConfigTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.root = find_project_root(Path(__file__))
        cls.config = load_config(project_root=cls.root)

    def test_default_split_is_complete(self):
        self.assertEqual(self.config.sample_games, 30_000)
        self.assertEqual(self.config.split.train_games, 23_000)
        self.assertEqual(self.config.split.calibration_games, 2_000)
        self.assertEqual(self.config.split.test_games, 5_000)
        self.assertEqual(self.config.split.total_games, self.config.sample_games)
        self.assertEqual(self.config.runtime.worker_threads, 8)
        self.assertEqual(self.config.model.family, "lightgbm")
        self.assertEqual(self.config.model.classification_strategy, "multiclass")
        self.assertFalse(self.config.model.tuning_enabled)

    def test_default_extracts_all_groups_and_trains_on_current_board(self):
        features = self.config.features
        self.assertTrue(all((features.use_fen, features.use_clock, features.use_eval_stats,
                             features.use_ratings, features.use_maia, features.use_maia_stockfish)))
        self.assertEqual(self.config.training_features, TrainingFeatures(
            use_fen=True, use_clock=False, use_stockfish=False, use_ratings=False,
            use_maia=False, use_maia_stockfish=False, use_history=False,
        ))

    def test_training_switches_are_optional_strict_booleans(self):
        original = load_config("configs/default_original.toml", project_root=self.root)
        self.assertEqual(original.training_features, TrainingFeatures())
        text = original.source_file.read_text(encoding="utf-8")
        with TemporaryDirectory() as directory:
            path = Path(directory) / "experiment.toml"
            for setting in ('use_maia = "false"', "use_clock = 1", "use_rating = true"):
                path.write_text(text.replace("[training_features]", "[training_features]\n" + setting))
                with self.subTest(setting=setting), self.assertRaises(ConfigError):
                    load_config(path, project_root=self.root)
            path.write_text(text.replace("[training_features]", "[training_features]\nuse_maia = false"))
            loaded = load_config(path, project_root=self.root)
            self.assertEqual(loaded.training_features, TrainingFeatures(use_maia=False))
            self.assertEqual(loaded.features, original.features)

    def test_cpl_bands_are_exclusive_and_contiguous(self):
        bands = self.config.targets.bands
        self.assertIsNone(bands[0].minimum)
        self.assertIsNone(bands[-1].maximum)
        for left, right in pairwise(bands):
            self.assertEqual(left.maximum, right.minimum)

    def test_output_paths_are_project_relative(self):
        for path in self.config.paths.output_directories:
            self.assertTrue(path.is_relative_to(self.root))

    def test_active_outputs_use_new_results_root(self):
        active_root = self.root / "results" / "new results"
        self.assertEqual(self.config.paths.results_dir, active_root)
        self.assertTrue(self.config.paths.model_runs_dir.is_relative_to(active_root))
        self.assertTrue(self.config.paths.fen_search_dir.is_relative_to(active_root))
        self.assertTrue(self.config.paths.logs_dir.is_relative_to(active_root))

    def test_default_and_original_sources(self):
        self.assertEqual(self.config.source_format, "maia_stockfish")
        self.assertEqual(
            self.config.paths.data_csv,
            self.root / "data" / "games_with_maia_stockfish.csv",
        )
        original = load_config("configs/default_original.toml", project_root=self.root)
        self.assertEqual(original.source_format, "moves")
        self.assertEqual(original.paths.data_csv, self.root / "data" / "data_higher_ELO.csv")
        self.assertEqual(original.sample_games, 24_000)
        self.assertEqual(original.split.total_games, original.sample_games)

    def test_usable_game_split_may_be_smaller_than_source_sample(self):
        comparison = load_config(
            "configs/m1_t04a_23955_games.toml", project_root=self.root,
        )
        self.assertEqual(comparison.sample_games, 24_000)
        self.assertEqual(comparison.split.total_games, 23_955)


@pytest.mark.parametrize(("original", "replacement", "error"), [
    ("use_clock = false", 'use_clock = "false"', r"\[features\]\.use_clock.*boolean"),
    ("worker_threads = 8", "worker_threads = 8.5", r"\[runtime\]\.worker_threads.*integer"),
    ("worker_threads = 8", "worker_threads = true", r"\[runtime\]\.worker_threads.*integer"),
])
def test_invalid_toml_type_is_rejected(tmp_path, original, replacement, error):
    root = find_project_root(Path(__file__))
    config = (root / "configs" / "default.toml").read_text(encoding="utf-8")
    assert original in config
    path = tmp_path / "config.toml"
    path.write_text(config.replace(original, replacement), encoding="utf-8")
    with pytest.raises(ConfigError, match=error):
        load_config(path, project_root=root)


if __name__ == "__main__":
    unittest.main()

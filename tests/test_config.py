import unittest
from itertools import pairwise
from pathlib import Path

import pytest

from chess_complexity.config import ConfigError, load_config
from chess_complexity.paths import find_project_root


class DefaultConfigTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.root = find_project_root(Path(__file__))
        cls.config = load_config(project_root=cls.root)

    def test_default_split_is_complete(self):
        self.assertEqual(self.config.sample_games, 24_000)
        self.assertEqual(self.config.split.total_games, self.config.sample_games)
        self.assertEqual(self.config.runtime.worker_threads, 8)
        self.assertEqual(self.config.model.family, "lightgbm")
        self.assertEqual(self.config.model.classification_strategy, "multiclass")
        self.assertFalse(self.config.model.tuning_enabled)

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

    def test_default_dataset_matches_higher_elo_source(self):
        self.assertEqual(
            self.config.paths.data_csv,
            self.root / "data" / "data_higher_ELO.csv",
        )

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

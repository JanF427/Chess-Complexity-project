import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from chess_complexity.checkpoints import (
    CheckpointCompatibilityError,
    create_checkpoint,
    load_checkpoint,
)
from chess_complexity.config import load_config
from chess_complexity.data.pipeline import (
    DatasetValidationError,
    load_game_sample,
    reconstruct_pre_move_positions,
)
from chess_complexity.features.fen import extract_fen_features, fen_feature_group_columns
from chess_complexity.paths import ProjectPaths, find_project_root

GROUPS = (
    "material_piece_count", "mobility", "castling_king_history", "center_pawn_structure",
    "loose_hanging_material", "captures_contact", "checks_king_danger", "tactical_motifs",
    "king_adjacent_hanging", "queen_activity", "passed_pawns", "heavy_piece_infiltration",
    "game_progress", "direct_threats", "king_escape", "open_file_pressure", "phase_flags",
    "move_safety", "static_exchange", "choice_difficulty", "forcing_threats", "sound_tactics",
    "pawn_races",
)


def rows(game: int) -> list[dict[str, object]]:
    common = {"GameNum": game, "GameID": f"https://example/{game}", "TimeControl": "180+0", "WhiteElo": 2400, "BlackElo": 2400, "Clock": "0:03:00"}
    return [
        common | {"MoveNumber": 1, "Player": "w", "MoveUCI": "e2e4", "FEN": "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1", "CPL": 0.0},
        common | {"MoveNumber": 1, "Player": "b", "MoveUCI": "e7e5", "FEN": "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2", "CPL": 0.1},
        common | {"MoveNumber": 2, "Player": "w", "MoveUCI": "g1f3", "FEN": "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2", "CPL": 0.2},
    ]


class FeatureContractTests(unittest.TestCase):
    def test_full_legacy_manifest_and_advanced_positions(self):
        manifest = fen_feature_group_columns(GROUPS)
        self.assertEqual(len(manifest), 23)
        self.assertEqual(sum(len(columns) for columns in manifest.values()), 318)
        config = {name: True for name in GROUPS}
        mate = extract_fen_features("7k/5Q2/6K1/8/8/8/8/8 w - - 0 1", config)
        promotion = extract_fen_features("k7/4P3/8/8/8/8/8/7K w - - 0 1", config)
        self.assertGreater(mate["own_mate_in_one_moves"], 0)
        self.assertEqual(promotion["own_immediate_promotion_moves"], 1)

    def test_reconstruction_rejects_bad_post_fen_and_duplicates(self):
        frame = pd.DataFrame(rows(1))
        frame.loc[1, "FEN"] = frame.loc[0, "FEN"]
        with self.assertRaises(DatasetValidationError):
            reconstruct_pre_move_positions(frame)

    def test_chunked_sampling_is_deterministic_and_retains_complete_games(self):
        with TemporaryDirectory() as temp:
            source = Path(temp) / "source.csv"
            pd.DataFrame(rows(1) + rows(2) + rows(3)).to_csv(source, index=False)
            first = load_game_sample(source, games=2, random_sample=False, seed=1, chunk_rows=2)
            random_a = load_game_sample(source, games=2, random_sample=True, seed=3, chunk_rows=2)
            random_b = load_game_sample(source, games=2, random_sample=True, seed=3, chunk_rows=2)
            self.assertEqual(set(first["GameNum"]), {1, 2})
            self.assertEqual(set(random_a["GameNum"]), set(random_b["GameNum"]))
            self.assertEqual(random_a.groupby("GameNum").size().tolist(), [3, 3])
        frame = pd.DataFrame(rows(1))
        frame.loc[2, "Player"] = "b"
        with self.assertRaises(DatasetValidationError):
            reconstruct_pre_move_positions(frame)


class CheckpointTests(unittest.TestCase):
    def test_checkpoint_is_immutable_and_reloads_exactly(self):
        root = find_project_root(Path(__file__))
        base = load_config("configs/default_original.toml", project_root=root)
        with TemporaryDirectory() as temp:
            temp_root = Path(temp)
            source = temp_root / "source.csv"
            pd.DataFrame(rows(1) + rows(2)).to_csv(source, index=False)
            paths = ProjectPaths(temp_root, source, temp_root / "results", temp_root / "model_runs", temp_root / "fen_search", temp_root / "logs")
            config = replace(base, paths=paths, sample_games=2, chunk_rows=2, runtime=replace(base.runtime, worker_threads=1))
            checkpoint = create_checkpoint(config, random_sample=False)
            loaded = load_checkpoint(checkpoint, config, random_sample=False)
            self.assertEqual(loaded["game_id"].nunique(), 2)
            self.assertEqual(len(pd.read_csv(checkpoint / "feature_columns.csv")), 318)
            self.assertNotIn("log_cpl", loaded.columns)
            self.assertNotIn("preassigned_data_split", loaded.columns)
            with self.assertRaises(CheckpointCompatibilityError):
                load_checkpoint(checkpoint, config, games=1, random_sample=False)

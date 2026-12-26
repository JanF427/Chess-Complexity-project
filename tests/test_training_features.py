"""Use one real checkpoint and sealed synthetic Maia cache for all four experiments."""

import json
from dataclasses import replace

import chess
import numpy as np
import pandas as pd
import pytest
from test_maia import raw_game

from chess_complexity.checkpoints import create_checkpoint, fingerprint
from chess_complexity.config import TrainingFeatures, load_config
from chess_complexity.features.clock import CLOCK_FEATURE_COLUMNS
from chess_complexity.inference.scoring import predict_fen, search_checkpoint
from chess_complexity.maia import extension
from chess_complexity.maia.features import EXTENSION_COLUMNS, MAIA_COLUMNS, RATING_COLUMNS
from chess_complexity.modeling.training import SPLIT_COLUMN, prepare_training, train_checkpoint
from chess_complexity.paths import ProjectPaths


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    source = tmp_path / "source.csv"
    games = [
        raw_game(game)[0].assign(
            GameID=f"game-{game}", WhiteElo=1800, BlackElo=2100,
            MoveUCI=["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6"],
            CPL=[0, 0.1, 0.5, 1.5, 3.0, 7.0],
        ) for game in (1, 2, 3)
    ]
    pd.concat(games, ignore_index=True).to_csv(source, index=False)
    default = load_config("configs/default_original.toml")
    config = replace(
        default, paths=ProjectPaths(tmp_path, source, tmp_path / "results", tmp_path / "models",
                                    tmp_path / "search", tmp_path / "logs"),
        sample_games=3, sample_games_randomly=False, maia_context_csv=source,
        split=replace(default.split, train_games=1, calibration_games=1, test_games=1),
        runtime=replace(default.runtime, worker_threads=1),
    )
    checkpoint = create_checkpoint(config)
    split = tmp_path / "split.csv"
    pd.DataFrame({"game_id": [1, 2, 3], SPLIT_COLUMN: ["train", "calibration", "test"]}).to_csv(
        split, index=False,
    )

    class FakeAdapter:
        def __init__(self, *args, **kwargs):
            self.provenance = {"upstream": extension.upstream_pin()}

        def predict(self, positions):
            policies = []
            for position in positions:
                moves = list(chess.Board(position.fen).legal_moves)
                policies.append({move.uci(): 1 / len(moves) for move in moves})
            return policies

    monkeypatch.setattr(extension, "MaiaAdapter", FakeAdapter)
    cache = tmp_path / "extension"
    extension.extract_standalone(checkpoint, config, cache, tmp_path / "unused.pt", batch_size=6)
    return config, checkpoint, split, cache


def test_same_games_and_targets_for_all_four_selections(inputs):
    config, checkpoint, split, cache = inputs
    baseline = prepare_training(checkpoint, config, split)
    assert len(baseline.predictors) == 318
    for maia, direct, expected in (
        (False, False, []), (True, False, MAIA_COLUMNS),
        (False, True, RATING_COLUMNS + list(CLOCK_FEATURE_COLUMNS)), (True, True, EXTENSION_COLUMNS),
    ):
        switches = TrainingFeatures(use_maia=maia, use_ratings=direct, use_clock=direct)
        selected = prepare_training(
            checkpoint, replace(config, training_features=switches), split, feature_extension=cache,
        )
        assert selected.predictors == baseline.predictors + expected
        assert selected.identities["feature_order"] == fingerprint({"columns": selected.predictors})
        assert selected.identities["split"] == baseline.identities["split"]
        keys = ["game_id", "ply_number", SPLIT_COLUMN, "log_cpl", "mistake_category"]
        pd.testing.assert_frame_equal(selected.frame[keys], baseline.frame[keys])
        assert ("feature_extension" in selected.identities) == bool(expected)


@pytest.mark.parametrize("ratings", [True, False], ids=["ratings-only", "clock-only"])
def test_context_groups_can_be_used_separately(ratings):
    from chess_complexity.maia.inference import feature_row
    from chess_complexity.modeling.training import select_predictors

    switches = TrainingFeatures(
        use_fen=False, use_maia=False, use_ratings=ratings, use_clock=not ratings,
    )
    base, extra, _ = select_predictors(
        {"fen": ["material"], "clock": [], "eval": []}, switches, has_extension=True,
    )
    assert base == []
    assert extra == (RATING_COLUMNS if ratings else list(CLOCK_FEATURE_COLUMNS))
    row, context = feature_row(
        {"selected_columns": extra}, chess.STARTING_FEN,
        mover_rating=1800 if ratings else None, opponent_rating=2100 if ratings else None,
        clock_seconds=None if ratings else 25, time_control=None if ratings else "180+2",
        preceding_fens=None, allow_history_padding=False,
    )
    assert context is None and list(row) == extra
    expected = [1800, 2100, -300] if ratings else [180, 2, 25, 25 / 180, 1, 0]
    np.testing.assert_allclose(row.iloc[0], expected)


def test_context_only_model_reloads_scores_and_searches_without_maia(inputs):
    config, checkpoint, split, cache = inputs
    switches = TrainingFeatures(use_fen=False, use_maia=False, use_ratings=True, use_clock=True)
    run = train_checkpoint(
        checkpoint, replace(config, training_features=switches), split_file=split,
        feature_extension=cache, model_family="dummy",
    )
    columns = RATING_COLUMNS + list(CLOCK_FEATURE_COLUMNS)
    assert pd.read_csv(run / "feature_columns.csv").column.tolist() == columns
    saved = json.loads((run / "training_config.json").read_text())
    assert saved["identities"]["training_features"]["use_maia"] is False
    result = predict_fen(run, chess.STARTING_FEN, mover_rating=1800, opponent_rating=2100,
                         clock_seconds=170, time_control="180+2")
    assert result["maia_context"] is None
    output, summary = search_checkpoint(
        run, checkpoint, split="test", top_n=5, max_games=1, output_root=config.paths.fen_search_dir,
    )
    assert summary["selected_game_ids"] == [3]
    assert summary["feature_order_sha256"] == result["feature_order_sha256"]
    predicted = pd.read_csv(output / "top_high_risk_fens.csv")
    for band in result["bands"]:
        np.testing.assert_allclose(predicted[f"p_{band['name']}"], band["probability"])

"""Contracts for Maia-weighted Stockfish move-quality features."""

from pathlib import Path

import chess
import numpy as np
import pandas as pd
import pytest

from chess_complexity.maia import stockfish
from chess_complexity.modeling.training import SPLIT_COLUMN, TrainingContractError, filter_pre_move_clock


BANDS = [
    {"name": "accurate", "minimum": None, "maximum": .3},
    {"name": "inaccuracy", "minimum": .3, "maximum": 1.},
    {"name": "mistake", "minimum": 1., "maximum": 2.},
    {"name": "blunder", "minimum": 2., "maximum": 5.},
    {"name": "severe_blunder", "minimum": 5., "maximum": None},
]


class _Score:
    def __init__(self, score):
        self.score_value = score

    def pov(self, color):
        return self

    def score(self, mate_score):
        return self.score_value


class _Engine:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def configure(self, options):
        assert options == {"Threads": 1, "Hash": 256}

    def analyse(self, board, limit, root_moves):
        move = root_moves[0]
        # The first UCI move receives the best score; all other moves lose a pawn.
        return {"score": _Score(100 if move.uci() == "a2a3" else 0), "nodes": limit.nodes,
                "depth": 12, "seldepth": 16, "time": .01}


def test_complete_legal_move_mass_and_score_orientation(monkeypatch):
    board = chess.Board()
    legal = sorted(move.uci() for move in board.legal_moves)
    policy = {move: 1 / len(legal) for move in legal}
    monkeypatch.setattr(chess.engine.SimpleEngine, "popen_uci", lambda path: _Engine())
    features, candidates = stockfish.evaluate_position(board.fen(), policy, engine_path=Path("ignored"),
                                                        nodes=100, hash_mb=256, bands=BANDS)
    assert list(features) == list(stockfish.BAND_COLUMNS)
    assert sum(features.values()) == pytest.approx(1)
    assert len(candidates) == len(legal)
    assert candidates[0]["uci"] == "a2a3" and candidates[0]["loss_pawns"] == 0
    assert all(item["band"] in {band["name"] for band in BANDS} for item in candidates)


def test_policy_and_band_contracts_are_strict(monkeypatch):
    board = chess.Board()
    policy = {move.uci(): 1 / board.legal_moves.count() for move in board.legal_moves}
    policy.pop(next(iter(policy)))
    with pytest.raises(ValueError, match="cover every legal"):
        stockfish.evaluate_position(board.fen(), policy, engine_path=Path("ignored"),
                                    nodes=100, hash_mb=256, bands=BANDS)
    with pytest.raises(ValueError, match="exactly one"):
        stockfish._band(.5, [{"name": "a", "minimum": None, "maximum": 1.},
                              {"name": "b", "minimum": .3, "maximum": None}])


def test_clock_filter_keeps_boundary_and_reports_assigned_games():
    frame = pd.DataFrame({"game_id": [1, 1, 2, 3], SPLIT_COLUMN: ["train", "train", "calibration", "test"],
                          "own_pre_move_clock_seconds": [29., 30., np.nan, 31.]})
    kept, record = filter_pre_move_clock(frame)
    assert kept.game_id.tolist() == [1, 3]
    assert record["counts"]["train"] == {"assigned_games": 1, "retained_games": 1,
                                           "assigned_rows": 2, "retained_rows": 1}
    with pytest.raises(TrainingContractError, match="requires"):
        filter_pre_move_clock(frame.drop(columns="own_pre_move_clock_seconds"))


def test_join_requires_identical_ordered_keys():
    base = pd.DataFrame({"game_id": [1, 2], "ply_number": [3, 4], "old": [1., 2.]})
    extension = pd.DataFrame({"game_id": [1, 2], "ply_number": [3, 4],
                              **{name: [.2, .2] for name in stockfish.BAND_COLUMNS}})
    joined = stockfish.join_extension(base, extension)
    assert joined.columns.tolist()[-5:] == list(stockfish.BAND_COLUMNS)
    with pytest.raises(ValueError, match="identical ordered"):
        stockfish.join_extension(base, extension.iloc[::-1])

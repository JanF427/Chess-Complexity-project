import chess
import numpy as np
import pandas as pd
import pytest

from chess_complexity.features.board76 import GROUPS, HAND, MOVE, describe, chain
from chess_complexity.modeling.distill76 import COLUMNS, aggregate, folds, examples


def test_feature_contract():
    assert [len(g) for g in GROUPS.values()] == [12, 10, 12, 8, 10, 8, 8, 8]
    assert len(set(COLUMNS)) == 76
    assert chain({1: 2, 2: 3, 3: 1}, 1) == 3
    assert chain({}, 1) == 0


@pytest.mark.parametrize("fen", [chess.STARTING_FEN,
    "4k3/P7/8/8/8/8/8/4K3 w - - 0 1",
    "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 18",
    "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 10"])
def test_all_legal(fen):
    hand, moves, x = describe(fen)
    assert list(hand) == HAND
    assert moves == sorted(m.uci() for m in chess.Board(fen).legal_moves)
    assert x.shape == (len(moves), len(MOVE))
    assert np.isfinite(x).all() and np.isfinite(list(hand.values())).all()
    assert hand["plausible_move_count"] == (hand["plausible_unsafe_move_count"] +
                                            hand["plausible_safe_move_count"])


def test_game_folds():
    split = pd.DataFrame({"partition": ["train"]*9 + ["test", "validation", "calibration"]})
    mapping = folds(split, 43)
    assert set(mapping) == set(range(9))
    assert mapping == folds(split.iloc[::-1], 43)
    assert set(mapping.values()) == {0, 1, 2}


def test_reserved_teacher_is_never_read(tmp_path):
    p = tmp_path/"rows.csv"
    p.write_text("GameID,ply_number,pre_fen,maia_move_count\ng,23,fen,invalid\n")
    keys = pd.DataFrame({"GameID": ["g"], "ply_number": [23]})
    assert list(examples(p, keys, {}, False)) == [(("g", 23), -1, "fen", {}, {})]


def test_probability_boundaries_and_offsets():
    x = np.zeros((3, len(MOVE)))
    pred = dict(retained=np.ones(3), logprob=np.log([.25, .75, .1]), loss=np.array([0, 4, 20]),
                band=np.eye(5)[[0, 3, 4]])
    results = aggregate(x, [2, 1], pred)
    np.testing.assert_allclose(results[:, 8], [3, 10])
    np.testing.assert_allclose(results[:, 10], [4, 10])
    np.testing.assert_allclose(results[:, -5:].sum(axis=1), 1)
    np.testing.assert_allclose(results[:, 0], [.75, 1])

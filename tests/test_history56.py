import chess
import numpy as np
import pytest

from chess_complexity.features.history56 import COLUMNS, GROUPS, history


def game(moves):
    board = chess.Board()
    rows = []
    for i, move in enumerate(moves.split()):
        before = board.fen() if i else ""
        board.push_uci(move)
        rows.append((i, before, move, board.fen()))
    return rows


def test_prior_only_and_excluded_context():
    rows = game("e2e4 d7d5 e4d5 d8d5")
    altered = game("e2e4 d7d5 e4d5 g8f6")
    a = list(history(rows, {3}))
    b = list(history(altered, {3}))
    assert a[0][:2] == (3, 2)
    np.testing.assert_equal(a[0][2], b[0][2])
    values = dict(zip(COLUMNS, a[0][2], strict=True))
    assert values["last_move_capture"] == 1
    assert values["last_move_capture_value"] == 1
    assert values["material_balance_change"] == -1
    assert values["recapture_count"] == 1
    assert values["previously_moved_piece_captured"] == 1
    assert values["recent_capture_count"] == 1
    assert len(set(COLUMNS)) == 56


def test_prefix_and_transition():
    rows = game("g1f3 g8f6 f3g1 f6g8 g1f3 g8f6")
    records = list(history(rows, {1, 2, 5}))
    assert [len(g) for g in GROUPS.values()] == [10, 12, 8, 10, 8, 8]
    assert records[0][1] == 0
    assert records[0][2][0] == 0
    assert np.isnan(records[0][2][8])
    assert np.isnan(records[1][2][-1])
    assert records[-1][2][COLUMNS.index("previous_position_occurrences")] == 1
    with pytest.raises(ValueError, match="gap"):
        list(history(rows[:2]+rows[3:], {3}))


def test_side_to_move_and_no_cross_game_history():
    rows = game("e2e4 d7d5 e4d5 d8d5 b1c3")
    result = list(history(rows, {4}))
    values = dict(zip(COLUMNS, result[0][2], strict=True))
    assert values["consecutive_captures"] == 2
    assert values["same_square_exchange_length"] == 2
    assert values["material_balance_change"] == -1
    assert values["last_move_piece_type"] == chess.QUEEN
    assert list(history(rows, {1}))[0][1] == 0

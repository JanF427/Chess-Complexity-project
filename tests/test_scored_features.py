"""Outcome-independent candidate statistics from a retained policy and scored moves."""

import math
from dataclasses import replace

import chess
import pytest

from chess_complexity.config import load_config
from chess_complexity.maia.scored import RETAINED_COLUMNS, extract_candidates, feature_groups


def _config(*, maia=False, engine=True, combined=True):
    base = load_config()
    return replace(base, features=replace(
        base.features, use_eval_stats=engine, use_maia=maia, use_maia_stockfish=combined,
    ))


def _row(black=False):
    board = chess.Board()
    if black:
        board.push_san("e4")
    moves = sorted(move.uci() for move in board.legal_moves)
    row = {
        "pre_fen": board.fen(), "maia_move_count": "5", "maia_retained_mass": "0.96",
        "maia_omitted_mass": "0.04", "maia_status": "ok", "stockfish_status": "ok",
    }
    for i, score in enumerate([60, 90, 30, -5, 15], 1):
        row[f"sf_top_move_{i}"] = moves[i - 1]
        row[f"sf_top_score_type_{i}"] = "cp"
        row[f"sf_top_score_value_{i}"] = str(score)
    for i, score in enumerate([330, 300, 230, 130, -170], 1):
        row[f"maia_move_{i}"] = moves[i + 4]
        row[f"maia_probability_{i}"] = str([.40, .25, .15, .10, .06][i - 1])
        row[f"maia_score_type_{i}"] = "cp"
        row[f"maia_score_value_{i}"] = str(score)
    return row


@pytest.mark.parametrize("black", [False, True])
def test_independent_ranking_union_best_and_exact_band_edges(black):
    config = _config()
    row = _row(black)
    output = extract_candidates(row, config)
    groups = feature_groups(config)
    assert len(groups["eval"]) == 12
    assert list(output) == groups["eval"] + groups["maia_stockfish"] + ["maia_omitted_mass"]
    assert output["best_eval"] == .90
    assert output["best_second_eval_gap"] == .30
    assert output["avg_top_5_eval_gap"] == .65
    assert output["top_eval_range"] == .95
    assert output["forced_line_playable_moves"] == 5
    masses = [output[name] for name in groups["maia_stockfish"]]
    assert masses == pytest.approx([.40, .25, .15, .10, .06])
    assert sum(masses) == pytest.approx(.96)
    assert output["maia_omitted_mass"] == .04

    # Neither the played-only score nor the post-move board can affect predictors.
    row.update(MoveUCI="a1a8", played_score_type="cp", played_score_value="9000",
               FEN="invalid", CPL="9000", Eval="999", Eval_Var1="999")
    assert extract_candidates(row, config) == pytest.approx(output, nan_ok=True)


def test_stockfish_only_best_can_dominate_retained_moves():
    row = _row()
    row["sf_top_score_value_1"] = "830"
    output = extract_candidates(row, _config(engine=False))
    assert output["maia_sf_probability_severe_blunder"] == pytest.approx(.96)
    assert "best_eval" not in output


@pytest.mark.parametrize("mate,sign", [("+0", 1), ("-0", -1), ("-3", -1), ("4", 1)])
def test_signed_mates_are_already_mover_relative(mate, sign):
    row = _row(black=True)
    for i in range(1, 6):
        row[f"sf_top_score_type_{i}"] = "mate"
        row[f"sf_top_score_value_{i}"] = mate
    result = extract_candidates(row, _config(combined=False))
    assert result["best_eval"] == sign * 50
    assert result["moves_to_mate"] == abs(int(mate))
    assert math.copysign(1, result["signed_mate_for_mover"]) == sign
    assert result["mate_for_mover"] == (sign > 0)
    assert result["mate_against_mover"] == (sign < 0)
    assert "maia_omitted_mass" not in result


def test_summary_uses_raw_retained_mass_and_no_engine_data():
    row = {k: v for k, v in _row().items() if "score" not in k and not k.startswith("sf_")}
    result = extract_candidates(row, _config(maia=True, engine=False, combined=False))
    assert list(result) == RETAINED_COLUMNS + ["maia_omitted_mass"]
    assert len(RETAINED_COLUMNS) == 18
    assert result["maia_retained_top1_probability"] == .40
    assert result["maia_retained_top5_mass"] == pytest.approx(.96)
    assert result["maia_retained_quiet_mass"] == pytest.approx(.96)
    entropy = -sum(p * math.log(p) for p in (.40, .25, .15, .10, .06))
    assert result["maia_retained_entropy"] == pytest.approx(entropy)
    assert result["maia_retained_normalized_entropy"] == pytest.approx(entropy / math.log(20))


@pytest.mark.parametrize("key,value", [
    ("maia_move_count", "0"), ("maia_probability_1", "nan"),
    ("maia_omitted_mass", "0.01"), ("maia_retained_mass", "0.8"),
    ("maia_move_1", "a1a8"), ("sf_top_move_2", "a1a8"),
    ("maia_score_type_1", "unknown"), ("stockfish_status", "failed"),
])
def test_invalid_candidate_inputs_are_rejected(key, value):
    with pytest.raises(ValueError):
        extract_candidates({**_row(), key: value}, _config())


def test_overlapping_move_scores_must_match():
    row = _row()
    row["maia_move_1"] = row["sf_top_move_1"]
    with pytest.raises(ValueError, match="Conflicting"):
        extract_candidates(row, _config())
    row["maia_score_value_1"] = row["sf_top_score_value_1"]
    result = extract_candidates(row, _config())
    assert result["maia_sf_probability_accurate"] == .25

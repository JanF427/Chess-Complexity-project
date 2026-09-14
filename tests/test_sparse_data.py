from dataclasses import replace

import pandas as pd
import pytest

from chess_complexity.data.sparse import selected_chunks
from chess_complexity.data.pipeline import reconstruct_pre_move_positions
from chess_complexity.maia.extension import build_context
from chess_complexity.maia.features import Position, validate_history
from chess_complexity.config import load_config
from test_correctness import source_rows


def test_sparse_history_clock_and_fen_match_complete_source_across_boundaries(tmp_path):
    raw = pd.DataFrame(source_rows(3))
    raw['BalancedTrainingRow'] = 0
    raw.loc[[7, 8, 16, 22, 35, 51, 60], 'BalancedTrainingRow'] = 1
    path = tmp_path / 'context.csv'
    raw.to_csv(path, index=False)
    sparse = pd.concat(list(selected_chunks(path, chunk_rows=7)), ignore_index=True)
    whole, _ = reconstruct_pre_move_positions(raw, use_clock=True)
    actual, _ = reconstruct_pre_move_positions(sparse, use_clock=True)
    expected = whole.loc[whole.BalancedTrainingRow.eq(1)]
    columns = ['GameNum', 'ply_number', 'pre_fen', 'own_pre_move_clock_seconds']
    pd.testing.assert_frame_equal(actual[columns].reset_index(drop=True), expected[columns].reset_index(drop=True))
    context = build_context(actual.rename(columns={'GameNum': 'game_id'}), raw)
    for row in context.itertuples():
        validate_history(Position(row.pre_fen, row.preceding_fens, row.mover_rating, row.opponent_rating))


def test_missing_clock_at_chunk_boundary_is_not_forward_filled(tmp_path):
    raw = pd.DataFrame(source_rows(1))
    raw['BalancedTrainingRow'] = 0
    raw.loc[8, 'BalancedTrainingRow'] = 1
    raw.loc[6, 'Clock'] = None
    path = tmp_path / 'context.csv'
    raw.to_csv(path, index=False)
    with pytest.raises(ValueError, match='eligible clock'):
        list(selected_chunks(path, chunk_rows=7))


def test_balanced_config_resolves_context_from_data_section():
    config = load_config('configs/balanced_maia_full.toml')
    assert config.maia_context_csv.name.endswith('complete_games.csv')
    assert config.paths.data_csv != config.maia_context_csv
    assert not config.features.use_clock  # added with ratings in Maia extension

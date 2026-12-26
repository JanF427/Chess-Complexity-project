"""Contracts for Maia-weighted Stockfish move-quality features."""

from pathlib import Path

import chess
import numpy as np
import pandas as pd
import pytest

from chess_complexity.maia import stockfish
from chess_complexity.modeling.training import (
    SPLIT_COLUMN,
    TrainingContractError,
    filter_pre_move_clock,
)

BANDS = [
    {"name": "accurate", "minimum": None, "maximum": .3},
    {"name": "inaccuracy", "minimum": .3, "maximum": 1.},
    {"name": "mistake", "minimum": 1., "maximum": 2.},
    {"name": "blunder", "minimum": 2., "maximum": 5.},
    {"name": "severe_blunder", "minimum": 5., "maximum": None},
]


class _Engine:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def configure(self, options):
        assert options == {"Threads": 1, "Hash": 256}

    def analyse(self, board, limit, game):
        move = board.peek()
        # The first UCI move receives the best score; all other moves lose a pawn.
        return {"score": chess.engine.PovScore(chess.engine.Cp(100 if move.uci() == "a2a3" else 0), not board.turn), "nodes": limit.nodes,
                "depth": 12, "seldepth": 16, "time": .01}


def test_complete_legal_move_mass_and_score_orientation(monkeypatch):
    board = chess.Board()
    legal = sorted(move.uci() for move in board.legal_moves)
    policy = {move: 1 / len(legal) for move in legal}
    monkeypatch.setattr(chess.engine.SimpleEngine, "popen_uci", lambda path: _Engine())
    features, candidates = stockfish.evaluate_position(board.fen(), policy, engine_path=Path("ignored"),
                                                        nodes=100, hash_mb=256, bands=BANDS, policy_mass=1)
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


def _policy(board=None):
    board = board or chess.Board()
    moves = sorted(move.uci() for move in board.legal_moves)
    policy = dict.fromkeys(moves, 0.)
    policy.update(zip(moves[:3], [.7, .26, .04]))
    return policy


def test_selection_smallest_prefix_ties_and_all_move_reference():
    board = chess.Board()
    policy = _policy(board)
    assert stockfish.select_moves(board, policy) == ['a2a3', 'a2a4']
    assert stockfish.select_moves(board, policy, .7) == ['a2a3']
    assert len(stockfish.select_moves(board, policy, 1)) == board.legal_moves.count()
    uniform = {m.uci(): .05 for m in board.legal_moves}
    assert stockfish.select_moves(board, uniform, .1) == ['a2a3', 'a2a4']


@pytest.mark.parametrize('mass', [0, -1, 1.1, float('nan'), float('inf')])
def test_invalid_cutoff_is_rejected(mass):
    with pytest.raises(ValueError, match='Policy mass'):
        stockfish.select_moves(chess.Board(), _policy(), mass)


@pytest.mark.parametrize('value', [-.1, float('nan'), float('inf')])
def test_invalid_policy_values_are_rejected(value):
    policy = _policy()
    policy['a2a3'] = value
    with pytest.raises(ValueError, match='finite nonnegative'):
        stockfish.select_moves(chess.Board(), policy)


def test_selected_probabilities_are_conditional(monkeypatch):
    monkeypatch.setattr(chess.engine.SimpleEngine, 'popen_uci', lambda path: _Engine())
    features, records = stockfish.evaluate_position(chess.STARTING_FEN, _policy(),
        engine_path=Path('ignored'), nodes=500_000, hash_mb=256, bands=BANDS)
    assert [r['uci'] for r in records] == ['a2a3', 'a2a4']
    assert sum(r['maia_probability'] for r in records) == pytest.approx(.96)
    assert features[stockfish.BAND_COLUMNS[0]] == pytest.approx(.7 / .96)
    assert features[stockfish.BAND_COLUMNS[2]] == pytest.approx(.26 / .96)
    assert sum(features.values()) == pytest.approx(1)


@pytest.mark.parametrize('black', [False, True])
@pytest.mark.parametrize('score,expected', [(chess.engine.Cp(123), -1.23),
    (chess.engine.Mate(3), -50), (chess.engine.Mate(-2), 50), (chess.engine.Mate(0), 50)])
def test_child_score_orientation_mates_and_fresh_search(monkeypatch, black, score, expected):
    board = chess.Board()
    if black:
        board.push_uci('e2e4')
    original_turn = board.turn
    tokens = []

    class Engine(_Engine):
        def analyse(self, child, limit, game):
            assert child.turn != original_turn
            assert child.peek().uci() in _policy(board)
            assert all(game is not token for token in tokens)
            tokens.append(game)
            return {'score': chess.engine.PovScore(score, child.turn), 'nodes': limit.nodes}

    monkeypatch.setattr(chess.engine.SimpleEngine, 'popen_uci', lambda path: Engine())
    _, records = stockfish.evaluate_position(board.fen(), _policy(board), engine_path=Path('ignored'),
        nodes=500_000, hash_mb=256, bands=BANDS)
    assert len(tokens) == 2
    assert all(r['score_pawns'] == expected for r in records)
    assert all(r['is_mate'] == score.is_mate() for r in records)


@pytest.mark.parametrize('loss,band', [(0, 0), (.299999, 0), (.3, 1), (.999999, 1),
    (1, 2), (1.999999, 2), (2, 3), (4.999999, 3), (5, 4)])
def test_exact_band_boundaries(loss, band):
    assert stockfish._band(loss, BANDS) == band


def test_score_subtraction_preserves_exact_band_edges(monkeypatch):
    class Engine(_Engine):
        def analyse(self, child, limit, game):
            cp = 780 if child.peek().uci() == 'a2a3' else 750
            return {'score': chess.engine.PovScore(chess.engine.Cp(cp), not child.turn)}
    monkeypatch.setattr(chess.engine.SimpleEngine, 'popen_uci', lambda path: Engine())
    _, records = stockfish.evaluate_position(chess.STARTING_FEN, _policy(),
        engine_path=Path('fake'), nodes=500_000, hash_mb=256, bands=BANDS)
    assert records[1]['loss_pawns'] == .3
    assert records[1]['band'] == 'inaccuracy'


@pytest.fixture
def sidecar_source(tmp_path, monkeypatch):
    from chess_complexity.checkpoints import sha256_file
    from chess_complexity.maia.extension import key_digest, write_json
    source = tmp_path / 'maia'
    source.mkdir()
    context = pd.DataFrame({'game_id': [1, 2, 3, 4, 5], 'ply_number': [2] * 5,
        'pre_fen': [chess.STARTING_FEN] * 5, 'own_pre_move_clock_seconds': [30., 31., 29., np.nan, 60.]})
    pd.to_pickle(context, source / 'context.pkl')
    pd.DataFrame({'game_id': [1, 2, 3, 4, 5],
        SPLIT_COLUMN: ['train', 'train', 'train', 'train', 'test']}).to_csv(source / 'split_game_ids.csv', index=False)
    write_json(source / 'identity.json', {'batch_size': 5, 'keys': key_digest(context), 'row_count': 5})
    pd.to_pickle({'features': context[stockfish.KEYS],
        'moves': [{'fen': chess.STARTING_FEN, 'policy': _policy()} for _ in range(5)]}, source / 'batch_000000.pkl')
    write_json(source / 'completion.json', {'status': 'complete',
        'files': {p.name: sha256_file(p) for p in source.iterdir()}})
    monkeypatch.setattr(chess.engine.SimpleEngine, 'popen_uci', lambda path: _Engine())
    monkeypatch.setattr(stockfish, '_uci_probe', lambda path: {'path': str(path), 'sha256': 'fake'})
    return source, tmp_path / 'sf'


def test_extract_resume_identity_and_read_only_completion(sidecar_source, monkeypatch):
    from chess_complexity.maia.extension import read_json
    source, output = sidecar_source
    stockfish.extract(source, output, Path('fake'), BANDS, workers=1)
    original_seal = (output / 'completion.json').read_bytes()
    cached = pd.read_pickle(output / 'batch_000000.pkl')
    assert cached['selection']['omitted_probability_mass'] == pytest.approx(.04)
    assert stockfish.load_extension(output).game_id.tolist() == [1, 2]
    monkeypatch.setattr(stockfish, 'evaluate_position', lambda *args, **kwargs: pytest.fail('Recomputed a completed batch'))
    stockfish.extract(source, output, Path('fake'), BANDS, workers=1)
    assert (output / 'completion.json').read_bytes() == original_seal
    # Removing only the completion marker simulates a stop after the last batch.
    (output / 'completion.json').unlink()
    stockfish.extract(source, output, Path('fake'), BANDS, workers=1)
    assert read_json(output / 'completion.json')['resumed_rows'] == 2
    for setting in ({'policy_mass': .9}, {'nodes': 1_000_000}, {'hash_mb': 128}):
        with pytest.raises(ValueError, match='resume identity'):
            stockfish.extract(source, output, Path('fake'), BANDS, workers=1, **setting)


@pytest.mark.parametrize('target', ['context.pkl', 'batch_000000.pkl', 'split_game_ids.csv'])
def test_maia_source_tampering_rejected_before_unpickle(sidecar_source, target):
    source, output = sidecar_source
    (source / target).write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='source seal'):
        stockfish.extract(source, output, Path('fake'), BANDS, workers=1)


def test_sidecar_tampering_and_missing_seal_entries(sidecar_source):
    from chess_complexity.maia.extension import read_json, write_json
    source, output = sidecar_source
    stockfish.extract(source, output, Path('fake'), BANDS, workers=1)
    seal = read_json(output / 'completion.json')
    seal['files'].pop('batch_000000.pkl')
    write_json(output / 'completion.json', seal)
    with pytest.raises(ValueError, match='missing required'):
        stockfish.load_extension(output)


def test_deadline_prevents_engine_work(sidecar_source, monkeypatch):
    source, output = sidecar_source
    monkeypatch.setattr(stockfish, 'evaluate_position', lambda *args, **kwargs: pytest.fail('Ran after deadline'))
    with pytest.raises(TimeoutError):
        stockfish.extract(source, output, Path('fake'), BANDS, deadline=0)
    assert not (output / 'completion.json').exists()


def test_pilot_pairs_keys_and_separates_two_kinds_of_drift(sidecar_source):
    from chess_complexity.maia.extension import read_json
    source, output = sidecar_source
    stockfish.pilot(source, output, Path('fake'), BANDS, workers=1, positions=2)
    report = read_json(output / 'pilot_report.json')
    assert report['nodes'] == {'pilot': 500_000, 'stability': 1_000_000}
    assert report['search_budget_drift']['maximum_absolute_band_probability_drift'] == 0
    assert report['candidate_selection_drift']['maximum_absolute_band_probability_drift'] > 0
    assert report['candidate_moves'] == 4
    assert report['legal_candidate_moves'] == 40
    low = stockfish.load_extension(output)
    for sub in ['stability_1000000_nodes', 'all_moves_500000_nodes']:
        stockfish.load_extension(output / sub, low[stockfish.KEYS])
    with pytest.raises(ValueError, match='exceed'):
        stockfish.pilot(source, output, Path('fake'), BANDS, stability_nodes=500_000)


def test_cli_defaults_and_policy_override():
    from chess_complexity.cli import build_parser
    args = ['extract-maia-stockfish-features', '--checkpoint', 'parent', '--feature-extension', 'out',
            '--time-budget-minutes', '1', '--maia-extension', 'maia', '--engine', 'engine']
    parsed = build_parser().parse_args(args)
    assert parsed.nodes == 500_000 and parsed.policy_mass == .95
    assert build_parser().parse_args(args + ['--policy-mass', '.9']).policy_mass == .9


def test_partial_resume_detects_corrupt_batch_before_unpickling(sidecar_source):
    source, output = sidecar_source
    stockfish.extract(source, output, Path('fake'), BANDS, workers=1)
    (output / 'completion.json').unlink()
    (output / 'batch_000000.pkl').write_bytes(b'not a pickle')
    with pytest.raises(ValueError, match='batch checksum'):
        stockfish.extract(source, output, Path('fake'), BANDS, workers=1)


def test_supervisor_forwards_selection_and_both_node_budgets(tmp_path, monkeypatch):
    from chess_complexity.run_jobs import JobState, execute_job
    (tmp_path / 'config.toml').write_bytes(Path('configs/maia_pilot.toml').read_bytes())
    # The supervisor checks that the configured CSV exists before invoking the mocked pilot.
    (tmp_path / 'data').mkdir()
    (tmp_path / 'data' / 'data_higher_ELO.csv').touch()
    calls = []
    monkeypatch.setattr(stockfish, 'pilot', lambda *args, **kwargs: calls.append(kwargs))
    launch = {'project_root': str(tmp_path), 'mode': 'maia-stockfish-pilot',
              'maia_extension': 'maia', 'stockfish_engine': 'engine',
              'stockfish_nodes': 600_000, 'stockfish_stability_nodes': 1_200_000,
              'stockfish_policy_mass': .9, 'stockfish_hash_mb': 256,
              'extraction_workers': 12, 'pilot_positions': 50, 'benchmark_minutes': 30}
    assert execute_job(tmp_path, launch, JobState(tmp_path))
    assert calls[0]['policy_mass'] == .9
    assert calls[0]['nodes'] == 600_000 and calls[0]['stability_nodes'] == 1_200_000

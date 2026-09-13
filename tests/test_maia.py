"""Policy, temporal leakage, immutable sidecar, and paired evaluation contracts."""

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import chess
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from chess_complexity.maia import extension as ext
from chess_complexity.maia.experiment import _ap, paired_bootstrap
from chess_complexity.maia.features import (
    EXTENSION_COLUMNS,
    MAIA_COLUMNS,
    Position,
    move_risks,
    summarize,
    validate_history,
)


def raw_game(game=1):
    board = chess.Board()
    rows = []
    for i, move in enumerate(("e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6")):
        player = "w" if board.turn else "b"
        fullmove = board.fullmove_number
        board.push_uci(move)
        rows.append({"GameNum": game, "MoveNumber": fullmove, "Player": player,
                     "FEN": board.fen(), "Clock": f"0:02:{50-i:02d}", "TimeControl": "180+2"})
    source = pd.DataFrame(rows)
    base = pd.DataFrame({"game_id": game, "ply_number": np.arange(3, 8),
                         "pre_fen": source.FEN.iloc[:-1].tolist(),
                         "WhiteElo": 1800., "BlackElo": 2100., "original": np.arange(5)})
    return source, base


def test_history_clock_and_outcome_invariance():
    source, frame = raw_game()
    context = ext.build_context(frame, source)
    assert context.iloc[0].preceding_fens == ()
    assert pd.isna(context.iloc[0].own_pre_move_clock_seconds)
    assert context.iloc[1].own_pre_move_clock_seconds == 170  # first white post-clock restored
    assert context.iloc[1].preceding_fens == (frame.iloc[0].pre_fen,)
    assert context.iloc[0].mover_rating == 2100
    assert context.iloc[1].mover_rating == 1800
    for row in context.itertuples(index=False):
        validate_history(Position(row.pre_fen, row.preceding_fens, row.mover_rating, row.opponent_rating))
    changed = source.assign(CPL=999, Eval=-999, MoveUCI="a1a8", Outcome="0-1")
    pd.testing.assert_frame_equal(context, ext.build_context(frame, changed))
    # Post-clock/current post-board changes cannot affect this row's predictors.
    changed.loc[2, "Clock"] = "0:00:01"
    changed.loc[2, "FEN"] = chess.STARTING_FEN
    one = ext.build_context(frame.iloc[[1]], changed)
    pd.testing.assert_frame_equal(context.iloc[[1]].reset_index(drop=True), one)


def test_game_boundaries_and_missing_plies():
    s1, b1 = raw_game(1)
    s2, b2 = raw_game(2)
    context = ext.build_context(pd.concat([b1, b2]), pd.concat([s1, s2]))
    assert context.iloc[5].preceding_fens == ()
    with pytest.raises(ValueError, match="missing ply"):
        ext.build_context(b1, s1.drop(index=2))
    board = chess.Board()
    board.push_uci("e2e4")
    with pytest.raises(ValueError, match="gap"):
        validate_history(Position(chess.STARTING_FEN, (board.fen(),), 2000, 2000))


def test_complete_policy_risk_and_ties():
    board = chess.Board()
    risks = move_risks(board.fen())
    policy = {r["uci"]: 1 / len(risks) for r in risks}
    result = summarize(board.fen(), policy, risks)
    assert list(result) == MAIA_COLUMNS
    assert len(EXTENSION_COLUMNS) == 27
    assert result["maia_normalized_entropy"] == pytest.approx(1)
    assert result["maia_top3_mass"] == pytest.approx(.15)
    assert result["maia_top1_risk"] == risks[0]["risk"]
    with pytest.raises(ValueError, match="every legal"):
        summarize(board.fen(), dict(list(policy.items())[1:]), risks)
    with pytest.raises(ValueError, match="normalized"):
        summarize(board.fen(), {k: 1 for k in policy}, risks)
    board.push_uci("f2f3")
    board.push_uci("e7e5")
    risk = {r["uci"]: r for r in move_risks(board.fen())}["g2g4"]
    assert risk["mate_in_one"] and risk["risk"] == 100


WEIGHTS = Path("results/new results/maia_weights/maia3-5m.pt")


@pytest.fixture(scope="module")
def adapter():
    pytest.importorskip("torch")
    pytest.importorskip("maia3")
    if not WEIGHTS.exists():
        pytest.skip("Pinned weights are local-only; no automatic downloads in tests.")
    from chess_complexity.maia.adapter import MaiaAdapter
    return MaiaAdapter(WEIGHTS, threads=2)


def test_official_adapter_orientation_special_moves_and_forced_move(adapter):
    ep = chess.Board()
    for move in ("e2e4", "a7a6", "e4e5", "d7d5"):
        ep.push_uci(move)
    boards = [chess.Board(), chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"),
              ep, chess.Board("7k/P7/8/8/8/8/8/7K w - - 0 1"),
              chess.Board("r7/8/8/8/8/2k5/8/K7 w - - 0 1")]
    boards += [b.mirror() for b in boards]
    policies = adapter.predict([Position(b.fen(), (), 1800, 2100) for b in boards])
    from maia3.utils import mirror_move
    for board, policy in zip(boards, policies, strict=True):
        assert set(policy) == {m.uci() for m in board.legal_moves}
        assert sum(policy.values()) == pytest.approx(1, abs=1e-6)
        assert all(np.isfinite(list(policy.values())))
        summarize(board.fen(), policy, move_risks(board.fen()))
    for policy, mirrored in zip(policies[:5], policies[5:], strict=True):
        for move, probability in policy.items():
            assert probability == pytest.approx(mirrored[mirror_move(move)], abs=1e-6)
    assert {"e1g1", "e1c1"}.issubset(policies[1])
    assert "e5d6" in policies[2]
    assert {"a7a8n", "a7a8b", "a7a8r", "a7a8q"}.issubset(policies[3])
    assert len(policies[4]) == 1
    forced = summarize(boards[4].fen(), policies[4], move_risks(boards[4].fen()))
    assert forced["maia_normalized_entropy"] == 0
    assert forced["maia_top1_probability"] == 1
    assert not adapter.model.training and all(not p.requires_grad for p in adapter.model.parameters())


def test_resumption_corruption_keys_and_base_preservation(tmp_path, monkeypatch):
    source, frame = raw_game()
    checkpoint, baseline, directory = tmp_path / "parent", tmp_path / "baseline", tmp_path / "extension"
    checkpoint.mkdir()
    baseline.mkdir()
    (checkpoint / ext.METADATA_NAME).write_text("{}")
    (baseline / "artifact_manifest.json").write_text("{}")
    parent = {"checkpoint_sha256": "a" * 64, "extraction_fingerprint": "b" * 64,
              "source": {"columns": list(source)}, "predictor_columns": ["original"]}
    split = pd.DataFrame({"game_id": [1], "preassigned_data_split": ["train"]})
    monkeypatch.setattr(ext, "prepare_reference", lambda *a: (frame, split, {}, parent))
    scans = []
    def scan(*args):
        scans.append(1)
        return ext.build_context(frame, source)
    monkeypatch.setattr(ext, "scan_context", scan)
    calls = []
    class FakeAdapter:
        def __init__(self, *args, **kwargs):
            self.provenance = {"upstream": ext.upstream_pin()}
        def predict(self, positions):
            calls.append(len(positions))
            if len(calls) == 2:
                raise RuntimeError("interruption")
            return [{m.uci(): 1 / chess.Board(p.fen).legal_moves.count()
                     for m in chess.Board(p.fen).legal_moves} for p in positions]
    monkeypatch.setattr(ext, "MaiaAdapter", FakeAdapter)
    config = SimpleNamespace(runtime=SimpleNamespace(worker_threads=1))
    args = checkpoint, config, baseline, tmp_path / "outer.csv", directory, tmp_path / "weights.pt"
    with pytest.raises(RuntimeError, match="interruption"):
        ext.extract(*args, batch_size=2)
    first_hash = ext.sha256_file(directory / "batch_000000.pkl")
    ext.extract(*args, batch_size=2)
    assert len(scans) == 1 and calls == [2, 2, 2, 1]
    assert ext.sha256_file(directory / "batch_000000.pkl") == first_hash
    extra = ext.load_extension(directory, frame, parent)
    joined = ext.join_extension(frame, extra)
    pd.testing.assert_frame_equal(joined[frame.columns], frame, check_exact=True)
    with pytest.raises(ValueError, match="exactly"):
        ext.load_extension(directory, frame.iloc[:-1], parent)
    with pytest.raises(ValueError, match="identical ordered"):
        ext.join_extension(frame, extra.iloc[::-1])
    (directory / "batch_000000.pkl").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="seal"):
        ext.load_extension(directory, frame, parent)


def test_standalone_extraction_uses_all_checkpoint_rows_without_reference_run(tmp_path, monkeypatch):
    source, frame = raw_game()
    checkpoint, directory = tmp_path / "parent", tmp_path / "extension"
    checkpoint.mkdir()
    (checkpoint / ext.METADATA_NAME).write_text("{}")
    parent = {"checkpoint_sha256": "a" * 64, "extraction_fingerprint": "b" * 64,
              "source": {"columns": list(source)}, "predictor_columns": ["original"]}
    context_identity = {"path": str((tmp_path / "context.csv").resolve()), "sha256": "c" * 64,
                        "size_bytes": 1, "modified_ns": 1, "columns": list(source)}
    monkeypatch.setattr(ext, "prepare_standalone", lambda *a: (frame, parent, context_identity))
    monkeypatch.setattr(ext, "scan_context", lambda *a: ext.build_context(frame, source))
    class FakeAdapter:
        def __init__(self, *args, **kwargs):
            self.provenance = {"upstream": ext.upstream_pin()}
        def predict(self, positions):
            return [{m.uci(): 1 / chess.Board(p.fen).legal_moves.count()
                     for m in chess.Board(p.fen).legal_moves} for p in positions]
    monkeypatch.setattr(ext, "MaiaAdapter", FakeAdapter)
    config = SimpleNamespace(runtime=SimpleNamespace(worker_threads=1))
    ext.extract_standalone(checkpoint, config, directory, tmp_path / "weights.pt", batch_size=2)
    identity = ext.read_json(directory / "identity.json")
    assert identity["mode"] == "standalone_checkpoint"
    assert identity["row_count"] == len(frame)
    assert not (directory / "split_game_ids.csv").exists()
    assert len(ext.load_extension(directory, frame, parent)) == len(frame)


def test_weighted_ap_and_paired_intervals():
    y = np.array([0., 1., 1., 0., 1.])
    p = np.array([.1, .4, .4, .8, .2])
    weights = np.array([2., 0., 3., 1., 2.])
    assert _ap(y, p, weights) == pytest.approx(average_precision_score(y, p, sample_weight=weights))
    rows = pd.DataFrame({"game_id": [1, 1, 2, 2, 3], "ply_number": [1, 2, 1, 2, 1],
                         "mistake_category": y.astype(int), "log_cpl": y,
                         "predicted_log_cpl": p})
    for kind in ("raw", "calibrated"):
        rows[f"{kind}_probability_a"] = 1 - p
        rows[f"{kind}_probability_b"] = p
    result = paired_bootstrap(rows, rows.copy(), ["a", "b"], repeats=20)
    assert (result.candidate_minus_baseline == 0).all()
    assert (result.ci_95_low == 0).all() and (result.ci_95_high == 0).all()


def test_explicit_padding_and_saved_dependency(adapter):
    from chess_complexity.maia.extension import extraction_settings
    from chess_complexity.maia.inference import feature_row
    record = {"dependency": adapter.provenance, "settings": extraction_settings()}
    kwargs = {"mover_rating": 2000, "opponent_rating": 2100, "preceding_fens": [],
              "clock_seconds": None, "time_control": None}
    with pytest.raises(ValueError, match="Missing Maia history"):
        feature_row(record, chess.STARTING_FEN, allow_history_padding=False, **kwargs)
    row, info = feature_row(record, chess.STARTING_FEN, allow_history_padding=True, **kwargs)
    assert list(row) == EXTENSION_COLUMNS and info["padded_positions"] == 7
    assert len(info["missing_clock_features"]) == 6


def test_official_adapter_fresh_process_parity(adapter):
    board = chess.Board()
    history = [board.fen()]
    board.push_uci("e2e4")
    current = Position(board.fen(), tuple(history), 2100, 1900)
    expected = adapter.predict([current])[0]
    script = """
import json, sys
from pathlib import Path
from chess_complexity.maia.adapter import MaiaAdapter
from chess_complexity.maia.features import Position
p = json.loads(sys.argv[2])
a = MaiaAdapter(Path(sys.argv[1]), threads=2)
print(json.dumps(a.predict([Position(p['fen'], tuple(p['history']), 2100, 1900)])[0]))
"""
    result = subprocess.run([sys.executable, "-c", script, str(WEIGHTS.resolve()),
                             json.dumps({"fen": board.fen(), "history": history})],
                            capture_output=True, text=True, check=True, timeout=30)
    actual = json.loads(result.stdout)
    assert actual == pytest.approx(expected, abs=1e-7)


def test_cli_maia_commands():
    from chess_complexity.cli import build_parser
    args = build_parser().parse_args(["benchmark-maia", "--checkpoint", "parent",
        "--feature-extension", "sidecar", "--output", "compare", "--time-budget-minutes", "5"])
    assert args.bootstrap_repeats == 500
    assert "upstream" in json.dumps(ext.upstream_pin())


def test_saved_booster_diagnostics_are_not_constructor_parameters():
    from lightgbm import LGBMRegressor

    from chess_complexity.maia.experiment import reference_fit_parameters
    from chess_complexity.modeling.training import _resolved_parameters
    X = pd.DataFrame({"position_feature": np.arange(100, dtype=float)})
    first = LGBMRegressor(n_estimators=2, num_leaves=4, min_child_samples=5,
                          verbosity=-1, random_state=42, n_jobs=1).fit(X, np.arange(100) % 7)
    saved = _resolved_parameters(first)
    assert "fitted_booster_parameters" in saved
    parameters = reference_fit_parameters({"regression_parameters": saved,
                                           "classification_parameters": saved})["regression"]
    reloaded = LGBMRegressor(**parameters, verbosity=-1, random_state=42, n_jobs=1)
    reloaded.fit(X, np.arange(100) % 7)
    np.testing.assert_array_equal(first.predict(X), reloaded.predict(X))

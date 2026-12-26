"""Regression cases from the active-code review; no production data is processed."""

import builtins
import json
import os
import time
from dataclasses import replace
from unittest.mock import patch

import chess
import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier

from chess_complexity.checkpoints import (
    CheckpointCompatibilityError,
    create_checkpoint,
    effective_extraction_config,
    load_checkpoint,
)
from chess_complexity.config import ConfigError, load_config, validate_config
from chess_complexity.data.pipeline import load_game_sample, reconstruct_pre_move_positions
from chess_complexity.features.eval import _eval_columns, extract_eval_features
from chess_complexity.features.fen import (
    _board_for_turn,
    _passed_pawn_squares,
    extract_fen_features,
)
from chess_complexity.modeling.training import (
    MODEL_FAMILIES,
    TrainingContractError,
    _check_predictions,
    _classification_metrics,
    _require_classes,
    _run_worker,
    _target_frame,
    benchmark_baselines,
    build_estimators,
    calibrate_classifier,
    load_model_run,
    predict_run,
    prepare_training,
    train_checkpoint,
)
from chess_complexity.paths import ProjectPaths


def source_rows(games=3):
    rows = []
    for game in range(games):
        board = chess.Board()
        for ply in range(26):
            row = {"GameNum": game, "GameID": str(game), "TimeControl": "180+5",
                   "WhiteElo": 2400, "BlackElo": 2400, "MoveNumber": board.fullmove_number,
                   "Player": "w" if board.turn else "b", "Clock": "0:02:50",
                   "CPL": (0.1, 0.5, 1.5, 3., 6.)[ply % 5]}
            uci = ("g1f3", "g8f6", "f3g1", "f6g8")[ply % 4]
            board.push_uci(uci)
            rows.append(row | {"MoveUCI": uci, "FEN": board.fen()})
    return rows


@pytest.fixture(scope="module")
def prepared_fixture(tmp_path_factory):
    root = tmp_path_factory.mktemp("correctness")
    source = root / "source.csv"
    pd.DataFrame(source_rows()).to_csv(source, index=False)
    base = load_config("configs/default_original.toml")
    config = replace(base, sample_games=3, sample_games_randomly=False,
                     split=replace(base.split, train_games=1, calibration_games=1, test_games=1),
                     runtime=replace(base.runtime, worker_threads=1),
                     features=replace(base.features, fen_feature_groups=("material_piece_count", "game_progress")),
                     paths=ProjectPaths(root, source, root / "results", root / "models",
                                        root / "fens", root / "logs"))
    checkpoint = create_checkpoint(config)
    return checkpoint, config, prepare_training(checkpoint, config)


def test_checked_position_never_generates_opponent_king_capture():
    fen = "k3r3/8/8/8/8/8/8/4K3 w - - 0 1"
    board = chess.Board(fen)
    with pytest.raises(ValueError, match="unavailable"):
        _board_for_turn(board, chess.BLACK)
    features = extract_fen_features(fen, dict.fromkeys(load_config().features.fen_feature_groups, True))
    assert features["own_legal_moves"] == len(list(board.legal_moves))
    assert np.isnan(features["opp_legal_moves"])
    assert np.isnan(features["opp_mate_in_one_moves"])
    assert np.isnan(features["opp_has_mate_in_one"])
    assert np.isnan(features["own_only_move_stops_mate_in_one"])
    assert features["opp_rooks"] == 1
    assert features["opp_in_check"] == 0
    board = chess.Board()
    board.push_uci("e2e4")
    assert _board_for_turn(board, chess.WHITE).ep_square is None


def test_hanging_perspective_and_passed_pawns_on_every_adjacent_file():
    features = extract_fen_features("8/8/8/8/8/2k5/1q6/1R5K w - - 0 1",
                                    {"loose_hanging_material": True, "static_exchange": True})
    assert features["own_attacked_undefended_pieces"] == features["own_hanging_pieces_corrected"] == 1
    assert features["opp_attacked_undefended_pieces"] == 0
    for file in "cde":
        board = chess.Board("7k/8/8/8/3P4/8/8/K7 w - - 0 1")
        board.set_piece_at(chess.parse_square(file + "5"), chess.Piece(chess.PAWN, chess.BLACK))
        assert not _passed_pawn_squares(board, chess.WHITE)


def test_clock_history_precedes_drop_and_does_not_double_increment():
    frame, _ = reconstruct_pre_move_positions(pd.DataFrame(source_rows(1)), use_clock=True)
    assert frame.loc[frame["Player"] == "w", "own_pre_move_clock_seconds"].iloc[0] == 170
    assert np.isnan(frame.loc[frame["Player"] == "b", "own_pre_move_clock_seconds"].iloc[0])


def test_sampling_retains_interleaved_game_rows(tmp_path):
    rows = source_rows(2)
    source = tmp_path / "interleaved.csv"
    pd.DataFrame(rows[:2] + rows[26:] + rows[2:26]).to_csv(source, index=False)
    sample = load_game_sample(source, games=1, random_sample=False, seed=42, chunk_rows=2)
    assert len(sample) == 26
    assert sample["GameNum"].unique().tolist() == [0]


@pytest.mark.parametrize("filename", ["../old.pkl", r"..\old.pkl", "C:/data.csv", "/data.pkl", "metadata.json"])
def test_unsafe_checkpoint_filename_rejected_before_extraction(filename):
    base = load_config()
    config = replace(base, features=replace(base.features, checkpoint_filename=filename))
    with pytest.raises(ConfigError):
        validate_config(config)
    with patch("chess_complexity.checkpoints.extract_frame") as extract:
        with pytest.raises(ConfigError):
            create_checkpoint(config)
        extract.assert_not_called()


def test_target_overlap_rejected_at_config_and_label_construction():
    base = load_config()
    config = replace(base, targets=replace(base.targets, bands=tuple(
        replace(band, minimum=None, maximum=None) for band in base.targets.bands)))
    with pytest.raises(ConfigError):
        validate_config(config)
    with pytest.raises(TrainingContractError, match="exactly once"):
        _target_frame(pd.DataFrame({"raw_cpl": [0, .5, 6]}), config)


def test_missing_evaluation_preserves_rank():
    with pytest.raises(ValueError, match="consecutively"):
        _eval_columns(pd.DataFrame(columns=["Eval_Var1", "Eval_Var3"]))
    values = extract_eval_features(pd.Series({"Player": "w", "Eval_Var1": None, "Eval_Var2": 2}),
                                  ["Eval_Var1", "Eval_Var2"], [], {"best_eval": True}, 100, 3, .3)
    assert np.isnan(values["best_eval"])


def test_metrics_use_all_classes_and_explain_undefined_values():
    metrics, bands = _classification_metrics(np.zeros(5, dtype=int),
                                            np.tile([.8, .05, .05, .05, .05], (5, 1)), list("abcde"))
    assert metrics["macro_f1"] == .2
    assert bands["roc_auc"].isna().all()
    assert bands["undefined_reason"].notna().all()


def test_calibration_has_no_hidden_five_fold_requirement():
    features = pd.DataFrame({"a": range(5)})
    classifier = DummyClassifier().fit(features, np.arange(5))
    calibrated = calibrate_classifier(classifier, features, np.arange(5))
    assert calibrated.predict_proba(features).shape == (5, 5)


@pytest.mark.parametrize("probabilities", [np.zeros((1, 5)), np.full((1, 5), np.nan),
                                         np.array([[-1, .5, .5, .5, .5]]), np.ones((1, 1))])
def test_invalid_predictions_rejected(probabilities):
    with pytest.raises(TrainingContractError):
        _check_predictions(np.zeros(1), probabilities, 1, 5)


@pytest.mark.parametrize("family", MODEL_FAMILIES)
def test_every_family_complete_artifacts_and_fresh_reload(prepared_fixture, family):
    checkpoint, config, prepared = prepared_fixture
    # Any source revalidation here would violate shared preparation.
    with patch("chess_complexity.modeling.training.load_checkpoint", side_effect=AssertionError("reloaded")):
        run = train_checkpoint(checkpoint, config, model_family=family, _prepared=prepared)
    metadata = json.loads((run / "training_config.json").read_text())
    assert metadata["fresh_process_reload"]["status"] == "passed"
    assert metadata["identities"] == prepared.identities
    load_model_run(run)
    model_file = run / "regression_model.joblib"
    saved = model_file.read_bytes()
    model_file.write_bytes(saved + b"corruption")
    with pytest.raises(TrainingContractError, match="corrupt"):
        load_model_run(run)
    model_file.write_bytes(saved)
    features = prepared.frame[prepared.predictors].iloc[:1].copy()
    with pytest.raises(TrainingContractError, match="order"):
        predict_run(run, features.iloc[:, ::-1])
    features[features.columns[0]] = "invalid"
    with pytest.raises(TrainingContractError, match="nonnumeric"):
        predict_run(run, features)
    # Corrupt only this disposable test run.
    (run / "artifact_manifest.json").write_text("{}")
    with pytest.raises(TrainingContractError, match="incomplete"):
        load_model_run(run)


def test_missing_dependency_is_actionable():
    original = builtins.__import__
    def blocked(name, *args, **kwargs):
        if name == "catboost":
            raise ImportError("unavailable in test")
        return original(name, *args, **kwargs)
    with patch("builtins.__import__", side_effect=blocked), pytest.raises(TrainingContractError, match="unavailable"):
        build_estimators("catboost", load_config())


def _sleep_worker(result):
    time.sleep(10)


def _crash_worker(result):
    os._exit(7)


def test_worker_deadline_and_native_failure():
    assert _run_worker(_sleep_worker, (), time.monotonic() + .1)["status"] == "timed_out"
    assert _run_worker(_crash_worker, (), time.monotonic() + 20)["status"] == "failed"
    assert _run_worker(_sleep_worker, (), time.monotonic() - 1)["status"] == "unstarted"


def test_suite_deadline_covers_preparation(prepared_fixture):
    checkpoint, config, _ = prepared_fixture
    suite, complete = benchmark_baselines(checkpoint, config, families=("dummy", "linear"),
                                          time_budget_minutes=.000001)
    assert not complete
    assert set(pd.read_csv(suite / "baseline_comparison.csv")["status"]) == {"unstarted"}
    assert json.loads((suite / "suite_metadata.json").read_text())["preparation"]["status"] != "complete"


def test_extractor_identity_and_old_checkpoint_rejected(prepared_fixture):
    checkpoint, config, _ = prepared_fixture
    original = effective_extraction_config(config)
    with patch("chess_complexity.checkpoints.extractor_identity", return_value={"changed": True}):
        assert effective_extraction_config(config) != original
        with pytest.raises(CheckpointCompatibilityError):
            load_checkpoint(checkpoint, config)


@pytest.mark.parametrize("family", ["linear", "extra-trees", "random-forest"])
def test_imputation_is_train_only_and_preserves_empty_columns(family):
    base = load_config()
    config = replace(base, runtime=replace(base.runtime, worker_threads=1))
    train = pd.DataFrame({"a": np.tile([1., 3., np.nan], 10), "empty": np.nan})
    calibration = pd.DataFrame({"a": [10000.] * 5, "empty": [10000.] * 5})
    _, classifier, _ = build_estimators(family, config)
    classifier.fit(train, np.tile(np.arange(5), 6))
    np.testing.assert_array_equal(classifier.named_steps["imputer"].statistics_, [2., 0.])
    calibrate_classifier(classifier, calibration, np.arange(5))
    np.testing.assert_array_equal(classifier.named_steps["imputer"].statistics_, [2., 0.])
    assert classifier.named_steps["imputer"].transform(train).shape[1] == 2


def test_absent_training_classes_rejected():
    frame = pd.DataFrame({"preassigned_data_split": ["train"] * 4, "mistake_category": range(4)})
    with pytest.raises(TrainingContractError, match="missing CPL classes"):
        _require_classes(frame, load_config())


def test_suite_preserves_failed_timed_out_and_unstarted_families(prepared_fixture):
    checkpoint, config, prepared = prepared_fixture
    outcomes = [{"status": "complete", "identities": prepared.identities},
                {"status": "failed", "reason": "dependency failure"},
                {"status": "timed_out", "reason": "budget"},
                {"status": "unstarted", "reason": "budget"}]
    with patch("chess_complexity.modeling.training._run_worker", side_effect=outcomes):
        suite, complete = benchmark_baselines(checkpoint, config, families=("dummy", "linear", "catboost"))
    assert not complete
    assert pd.read_csv(suite / "baseline_comparison.csv")["status"].tolist() == ["failed", "timed_out", "unstarted"]


def test_supplied_extract_checkpoint_must_exist(tmp_path, prepared_fixture):
    from chess_complexity.run_jobs import JobState, execute_job
    _, config, _ = prepared_fixture
    launch = {"project_root": str(config.paths.project_root), "mode": "extract",
              "checkpoint": str(tmp_path / "missing")}
    with patch("chess_complexity.run_jobs.load_config", return_value=config), pytest.raises(
        CheckpointCompatibilityError, match="missing",
    ):
        execute_job(tmp_path, launch, JobState(tmp_path))


def test_changed_source_during_extraction_rejected(tmp_path, prepared_fixture):
    _, config, prepared = prepared_fixture
    source = tmp_path / "source.csv"
    source.write_bytes(config.paths.data_csv.read_bytes())
    config = replace(config, paths=replace(config.paths, data_csv=source))
    def changed(*args, **kwargs):
        source.write_bytes(source.read_bytes() + b"\n")
        return prepared.frame, {"fen": prepared.predictors, "clock": [], "eval": []}, {}
    with patch("chess_complexity.checkpoints.extract_frame", side_effect=changed), pytest.raises(
        CheckpointCompatibilityError, match="Source changed",
    ):
        create_checkpoint(config)


def test_suite_rejects_incompatible_family_identities(prepared_fixture):
    checkpoint, config, prepared = prepared_fixture
    run = train_checkpoint(checkpoint, config, model_family="dummy", _prepared=prepared)
    outcome = {"status": "complete", "run": str(run), "worker_elapsed_seconds": 1,
               "peak_process_working_set_bytes": 1}
    other = prepared.identities | {"split": "different"}
    with patch("chess_complexity.modeling.training._run_worker", side_effect=[
        {"status": "complete", "identities": other}, outcome,
    ]):
        suite, complete = benchmark_baselines(checkpoint, config, families=("dummy",))
    assert not complete
    row = pd.read_csv(suite / "baseline_comparison.csv").iloc[0]
    assert row["status"] == "failed"
    assert "identities differ" in row["reason"]

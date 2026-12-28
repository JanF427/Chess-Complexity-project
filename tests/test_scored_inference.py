"""Replay the checkpoint preprocessing on a single row and on whole games."""

import csv
import json
from dataclasses import asdict, replace

import chess
import numpy as np
import pytest
from test_scored_pipeline import _game, scored

from chess_complexity.checkpoints import METADATA_NAME, create_checkpoint
from chess_complexity.cli import main
from chess_complexity.config import TrainingFeatures
from chess_complexity.inference import scoring
from chess_complexity.modeling.training import TrainingContractError, prepare_training


def _write(path, row):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    return path


def test_scored_prediction_and_search_match_training(scored, tmp_path, monkeypatch, capsys):
    checkpoint = create_checkpoint(scored)
    prepared = prepare_training(checkpoint, scored, require_classes=False)
    metadata = json.loads((checkpoint / METADATA_NAME).read_text())
    classes = [band.name for band in scored.targets.bands]
    training = {
        "checkpoint": {"path": str(checkpoint), "sha256": metadata["checkpoint_sha256"],
                       "extraction_fingerprint": metadata["extraction_fingerprint"]},
        "identities": prepared.identities, "class_order": classes, "target": asdict(scored.targets),
        "runtime": {"worker_threads": 1}, "probability_semantics": "test fixture",
    }
    (tmp_path / "training_config.json").write_text(json.dumps(training))
    (tmp_path / "artifact_manifest.json").write_text("{}")
    (tmp_path / "split_game_ids.csv").write_text("game_id\n3\n")
    models = (None, None, None, prepared.predictors, classes)
    monkeypatch.setattr(scoring, "_load_run", lambda run: (models, training))
    monkeypatch.setattr(scoring, "_split_games", lambda run, split: {3})
    seen = []

    def capture(models, features, training):
        assert list(features) == prepared.predictors
        seen.append(features.copy())
        return np.zeros(len(features)), np.full((len(features), 5), 0.2)

    monkeypatch.setattr(scoring, "_score_with_metadata", capture)
    expected = prepared.frame.loc[prepared.frame.game_id == 3, prepared.predictors]
    _, summary = scoring.search_checkpoint(tmp_path, checkpoint, split="train", top_n=5,
                                           max_games=1, output_root=scored.paths.fen_search_dir)
    assert summary["eligible_positions"] == summary["searched_positions"] == 2
    assert seen[0].prev_1_available.tolist() == [1, 1]
    np.testing.assert_allclose(seen[0], expected)

    _, failed, earlier, current = list(_game(3))
    current.update(Clock="invalid", FEN="invalid", CPL="999", played_score_value="999")
    path = _write(tmp_path / "one.csv", current)
    assert main(["predict-fen", "--model-run", str(tmp_path), "--fen", current["pre_fen"],
                 "--scored-row", str(path), "--clock-seconds", "173", "--time-control", "180+0",
                 "--preceding-fens", earlier["pre_fen"], "--format", "json"]) == 0
    assert json.loads(capsys.readouterr().out)["feature_columns"] == prepared.predictors
    np.testing.assert_allclose(seen[-1], expected.tail(1))

    with pytest.raises(TrainingContractError, match="clock-seconds"):
        scoring.predict_fen(tmp_path, current["pre_fen"], scored_row=path)
    with pytest.raises(TrainingContractError, match="--scored-row"):
        scoring.predict_fen(tmp_path, current["pre_fen"])
    with pytest.raises(TrainingContractError, match="status"):
        scoring.predict_fen(tmp_path, failed["pre_fen"], scored_row=_write(path, failed))
    training["identities"]["training_features"].pop("use_maia_stockfish")
    with pytest.raises(TrainingContractError, match="switches"):
        scoring.predict_fen(tmp_path, current["pre_fen"])


def test_native_ratings_require_no_candidates_or_live_maia(scored):
    checkpoint = create_checkpoint(scored)
    config = replace(scored, training_features=TrainingFeatures(
        use_fen=False, use_maia=False, use_ratings=True, use_stockfish=False,
        use_maia_stockfish=False, use_clock=False,
    ))
    prepared = prepare_training(checkpoint, config, require_classes=False)
    metadata = json.loads((checkpoint / METADATA_NAME).read_text())
    kwargs = dict(clock_seconds=None, time_control=None,
                  switches=prepared.identities["training_features"])
    row = scoring._fen_feature_row(chess.STARTING_FEN, metadata, prepared.predictors,
                                   mover_rating=1900, opponent_rating=2100, **kwargs)
    assert row.iloc[0].to_dict() == {
        "mover_rating": 1900, "opponent_rating": 2100, "rating_difference": -200,
    }
    with pytest.raises(TrainingContractError, match="ratings"):
        scoring._fen_feature_row(chess.STARTING_FEN, metadata, prepared.predictors, **kwargs)


def test_scored_row_checks_identity_status_and_engine(scored, tmp_path):
    checkpoint = create_checkpoint(scored)
    metadata = json.loads((checkpoint / METADATA_NAME).read_text())
    row = list(_game(1))[-1]
    path = tmp_path / "one.csv"
    for key, value, message in (
        ("pre_fen", chess.STARTING_FEN, "pre_fen"),
        ("maia_status", "failed", "status"),
        ("sf_limit_value", "20", "engine"),
        ("maia_probability_1", "1.5", "candidates"),
    ):
        _write(path, {**row, key: value})
        with pytest.raises(TrainingContractError, match=message):
            scoring._fen_feature_row(row["pre_fen"], metadata, metadata["predictor_columns"],
                                     clock_seconds=173, time_control="180+0", scored_row=path)
    with pytest.raises(TrainingContractError, match="exactly one"):
        scoring._read_scored_row(scored.paths.data_csv, row["pre_fen"])

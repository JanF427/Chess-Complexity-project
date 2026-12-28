"""Regression checks using real checkpoint and model artifacts."""
import json
from dataclasses import asdict, replace
from pathlib import Path

import chess
import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from test_checkpoint_pipeline import rows

from chess_complexity.checkpoints import create_checkpoint, fingerprint, sha256_file
from chess_complexity.cli import main
from chess_complexity.config import load_config
from chess_complexity.features.clock import CLOCK_FEATURE_COLUMNS
from chess_complexity.inference import scoring
from chess_complexity.modeling.training import (
    MODEL_FAMILIES,
    OneVsRestCalibrator,
    OneVsRestLightGBM,
    TrainingContractError,
    build_estimators,
    predict_run,
)
from chess_complexity.paths import ProjectPaths


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def seal(run):
    write_json(run / "artifact_manifest.json", {
        path.name: sha256_file(path) for path in run.iterdir()
        if path.is_file() and path.name != "artifact_manifest.json"
    })


def fit_models(run, config, features, family):
    labels = np.arange(len(features)) % 5
    regressor, classifier, _ = build_estimators(family, config)
    # Synthetic training fixture: sklearn's histogram binner cannot currently
    # fit columns containing only NaNs. Prediction is still tested on the
    # original feature rows, including their missing values.
    fit_features = features.fillna(0) if family == "hist-gradient-boosting" else features
    regressor.fit(fit_features, labels / 5)
    classifier.fit(fit_features, labels)
    calibrated = CalibratedClassifierCV(FrozenEstimator(classifier), method="sigmoid")
    calibrated.fit(features, labels)
    for name, model in (("regression_model", regressor), ("classification_raw_model", classifier),
                        ("classification_calibrated_model", calibrated)):
        joblib.dump(model, run / f"{name}.joblib")
    seal(run)


@pytest.fixture
def artifacts(tmp_path):
    source = tmp_path / "source.csv"
    pd.DataFrame([row for game in range(1, 16) for row in rows(game)]).to_csv(source, index=False)
    base = load_config("configs/default_original.toml")
    config = replace(base, paths=ProjectPaths(tmp_path, source, tmp_path / "results",
                     tmp_path / "models", tmp_path / "out", tmp_path / "logs"),
                     sample_games=15, sample_games_randomly=False,
                     runtime=replace(base.runtime, worker_threads=1))
    checkpoint = create_checkpoint(config)
    metadata = json.loads((checkpoint / "checkpoint_metadata.json").read_text())
    frame = pd.read_pickle(checkpoint / metadata["checkpoint_file"])
    run = tmp_path / "run"
    run.mkdir()
    columns = metadata["predictor_columns"]
    classes = [band.name for band in config.targets.bands]
    assignments = pd.DataFrame({"game_id": range(1, 16),
        "preassigned_data_split": ["train"] * 5 + ["calibration"] * 5 + ["test"] * 5})
    assignments.to_csv(run / "split_game_ids.csv", index=False)
    write_json(run / "training_config.json", {
        "checkpoint": {"path": str(checkpoint), "sha256": metadata["checkpoint_sha256"],
                       "extraction_fingerprint": metadata["extraction_fingerprint"]},
        "class_order": classes, "target": asdict(config.targets), "feature_count": len(columns),
        "probability_semantics": "five mutually exclusive multiclass probabilities",
        "runtime": {"worker_threads": 1}, "evaluation_partition": "inner_validation",
        "identities": {"split": fingerprint({"games": assignments.to_dict("records")})},
    })
    write_json(run / "completion.json", {"status": "complete"})
    write_json(run / "class_order.json", classes)
    pd.DataFrame({"column": columns}).to_csv(run / "feature_columns.csv", index=False)
    fit_models(run, config, frame[columns], "dummy")
    return run, checkpoint, metadata, frame, config


def search(artifacts, max_games=2):
    run, checkpoint, _, _, config = artifacts
    return scoring.search_checkpoint(run, checkpoint, split="test", top_n=20,
                                     max_games=max_games, output_root=config.paths.fen_search_dir)


def test_metadata_only_feature_parity_and_relocation(artifacts, monkeypatch):
    run, checkpoint, metadata, frame, _ = artifacts
    columns = metadata["predictor_columns"]
    fen = frame.pre_fen.iloc[0]
    row = scoring._fen_feature_row(fen, metadata, columns, clock_seconds=None, time_control=None)
    np.testing.assert_allclose(row.iloc[0], frame[columns].iloc[0], equal_nan=True)
    expected = predict_run(run, row)[1][0]
    (checkpoint / metadata["checkpoint_file"]).unlink()
    Path(metadata["source"]["path"]).unlink()
    relocated = checkpoint.with_name("relocated")
    checkpoint.rename(relocated)
    monkeypatch.setattr(pd, "read_pickle", lambda *_: pytest.fail("Single-FEN loaded a table"))
    result = scoring.predict_fen(run, fen, checkpoint_override=relocated)
    np.testing.assert_allclose([band["probability"] for band in result["bands"]], expected)
    assert result["bands"][1]["minimum"] == .3
    assert result["probability_semantics"]
    assert result["feature_order_sha256"] == fingerprint({"columns": columns})


def test_balanced_prior_adjustment_uses_saved_natural_population():
    correction = {
        "training_prior": {"a": .5, "b": .5},
        "calibration_prior": {"a": .9, "b": .1},
    }
    adjusted = scoring._prior_adjusted(np.asarray([[.5, .5]]), correction, ["a", "b"])
    np.testing.assert_allclose(adjusted, [[.9, .1]])


def test_prior_correction_parity_across_fen_search_and_prediction_api(artifacts):
    run, _, metadata, frame, _ = artifacts
    training = json.loads((run / "training_config.json").read_text())
    classes = training["class_order"]
    natural = [.60, .20, .10, .06, .04]
    training["prior_correction"] = {
        "recommended_probability_type": "raw_prior_adjusted",
        "training_prior": dict.fromkeys(classes, .2),
        "calibration_prior": dict(zip(classes, natural)),
    }
    write_json(run / "training_config.json", training)
    seal(run)
    expected = predict_run(run, frame[metadata["predictor_columns"]].iloc[:1])[1][0]
    np.testing.assert_allclose(expected, natural)
    result = scoring.predict_fen(run, frame.pre_fen.iloc[0])
    assert result["probability_type"] == "raw_prior_adjusted"
    np.testing.assert_allclose([band["probability"] for band in result["bands"]], expected)
    directory, summary = search(artifacts)
    assert summary["probability_type"] == "raw_prior_adjusted"
    rows = pd.read_csv(directory / "top_high_risk_fens.csv")
    np.testing.assert_allclose(rows[[f"p_{name}" for name in classes]].iloc[0], expected)


def test_standalone_maia_provenance_recovery_and_tampering(tmp_path, monkeypatch):
    from chess_complexity.maia import inference
    from chess_complexity.maia.features import EXTENSION_COLUMNS

    settings, upstream = {"version": 1}, {"revision": "test"}
    monkeypatch.setattr(inference, "extraction_settings", lambda: settings)
    monkeypatch.setattr(inference, "upstream_pin", lambda: upstream)
    write_json(tmp_path / "identity.json", {"settings": settings})
    write_json(tmp_path / "dependency.json", {"upstream": upstream})
    write_json(tmp_path / "completion.json", {"status": "complete", "files": {
        name: sha256_file(tmp_path / name) for name in ("identity.json", "dependency.json")
    }})
    record = {"path": str(tmp_path), "columns": EXTENSION_COLUMNS,
              "seal_sha256": sha256_file(tmp_path / "completion.json"),
              "identity_sha256": sha256_file(tmp_path / "identity.json")}
    training = {"identities": {"feature_extension": record}}
    restored = inference.extension_contract(training, ["base"], ["base"] + EXTENSION_COLUMNS)
    assert restored["dependency"]["upstream"] == upstream
    assert "dependency" not in record  # Do not mutate historical run metadata.
    write_json(tmp_path / "dependency.json", {"upstream": {"revision": "tampered"}})
    with pytest.raises(ValueError, match="provenance is corrupt"):
        inference.extension_contract(training, ["base"], ["base"] + EXTENSION_COLUMNS)


@pytest.mark.parametrize("family", MODEL_FAMILIES)
def test_loaded_predictions_match_existing_api(artifacts, family):
    run, _, metadata, frame, config = artifacts
    features = frame[metadata["predictor_columns"]]
    fit_models(run, config, features, family)
    models, _ = scoring._load_run(run)
    actual = scoring._score_loaded(models, features.iloc[:3], 1)
    for left, right in zip(actual, predict_run(run, features.iloc[:3])):
        np.testing.assert_allclose(left, right)
    for index in range(3):
        single = scoring._score_loaded(models, features.iloc[[index]], 1)
        np.testing.assert_allclose(single[1][0], actual[1][index])


def test_one_vs_rest_saved_normalization(artifacts):
    run, _, metadata, frame, config = artifacts
    features = frame[metadata["predictor_columns"]]
    labels = np.arange(len(features)) % 5
    classifier = OneVsRestLightGBM(config).fit(features, labels)
    calibrated = OneVsRestCalibrator(classifier).fit(features, labels)
    joblib.dump(classifier, run / "classification_raw_model.joblib")
    joblib.dump(calibrated, run / "classification_calibrated_model.joblib")
    seal(run)
    models, _ = scoring._load_run(run)
    np.testing.assert_allclose(scoring._score_loaded(models, features, 1)[1], predict_run(run, features)[1])


@pytest.mark.parametrize("fen", ["not-a-fen", "8/8/8/8/8/8/8/8 w - - 0 1",
    "7k/5Q2/7K/8/8/8/8/8 b - - 0 1", "8/8/8/8/8/8/8/K6k w - - 0 1",
    "7k/8/8/8/8/8/R7/K7 w - - 150 80"])
def test_invalid_and_terminal(fen):
    with pytest.raises(TrainingContractError):
        scoring._fen_feature_row(fen, {"extraction": {}}, [], clock_seconds=None, time_control=None)


@pytest.mark.parametrize("clock,tc", [(None, "180+2"), (-1, "180+2"), (float("nan"), "180+2"),
    (float("inf"), "180+2"), (10, None), (10, "0+2"), (10, "180+-2"), (10, "inf+0")])
def test_clock_validation(clock, tc):
    with pytest.raises(TrainingContractError):
        scoring._fen_feature_row(chess.STARTING_FEN, {"extraction": {"use_clock": True}},
                                 list(CLOCK_FEATURE_COLUMNS), clock_seconds=clock, time_control=tc)


def test_clock_values_and_unsupported_engine():
    result = scoring._fen_feature_row(chess.STARTING_FEN, {"extraction": {"use_clock": True}},
                                      list(CLOCK_FEATURE_COLUMNS), clock_seconds=30, time_control="180+2")
    assert result.own_pre_move_clock_fraction.iloc[0] == 30 / 180
    with pytest.raises(TrainingContractError, match="engine"):
        scoring._fen_feature_row(chess.STARTING_FEN, {"extraction": {"use_eval_stats": True}},
                                 [], clock_seconds=None, time_control=None)


def test_excluded_base_groups_need_no_engine_or_clock():
    extraction = {"use_fen": True, "use_clock": True, "use_eval_stats": True}
    row = scoring._fen_feature_row(
        chess.STARTING_FEN, {"extraction": extraction}, [], clock_seconds=None, time_control=None,
        switches={"use_fen": False, "use_clock": False, "use_stockfish": False},
    )
    assert row.shape == (1, 0)


def test_maia_without_direct_context_still_uses_ratings(monkeypatch):
    from chess_complexity.maia import inference
    from chess_complexity.maia.features import MAIA_COLUMNS

    class FakeAdapter:
        provenance = {"torch_version": "test"}

        def __init__(self, *args, **kwargs):
            pass

        def predict(self, positions):
            position, = positions
            assert (position.mover_rating, position.opponent_rating) == (1900, 2100)
            moves = list(chess.Board(position.fen).legal_moves)
            return [{move.uci(): 1 / len(moves) for move in moves}]

    monkeypatch.setattr(inference, "MaiaAdapter", FakeAdapter)
    record = {"selected_columns": MAIA_COLUMNS, "dependency": {
        "torch_version": "test", "threads": 1, "weights_path": "unused", "upstream": {},
    }}
    args = dict(mover_rating=1900, opponent_rating=2100, preceding_fens=[],
                allow_history_padding=True, clock_seconds=None, time_control=None)
    row, context = inference.feature_row(record, chess.STARTING_FEN, **args)
    assert list(row) == MAIA_COLUMNS
    assert context["missing_clock_features"] == []
    with pytest.raises(ValueError, match="ratings"):
        inference.feature_row(record, chess.STARTING_FEN, **{**args, "mover_rating": None})
    with pytest.raises(ValueError, match="history"):
        inference.feature_row(record, chess.STARTING_FEN, **{**args, "allow_history_padding": False})


def test_selected_order_and_saved_switches_are_checked(tmp_path):
    groups = {"fen": ["a", "b"], "clock": ["time"], "eval": []}
    write_json(tmp_path / "feature_group_manifest.json", groups)
    saved = {"use_fen": True, "use_stockfish": False, "use_clock": False,
             "use_maia": False, "use_ratings": False}
    training = {"identities": {"training_features": saved}}
    base = ["a", "b", "time"]
    assert scoring.model_feature_contract(tmp_path, training, base, ["a", "b"]) == (["a", "b"], None, None)
    for wrong in (["b", "a"], ["a"], base):
        with pytest.raises(TrainingContractError, match="order"):
            scoring.model_feature_contract(tmp_path, training, base, wrong)
    saved.pop("use_clock")
    with pytest.raises(TrainingContractError, match="switches"):
        scoring.model_feature_contract(tmp_path, training, base, ["a", "b"])


def test_extraction_tamper(artifacts):
    run, checkpoint, metadata, _, _ = artifacts
    metadata["extraction"]["use_clock"] = True
    write_json(checkpoint / "checkpoint_metadata.json", metadata)
    with pytest.raises(TrainingContractError, match="fingerprint"):
        scoring.predict_fen(run, chess.STARTING_FEN)


def test_corruption_and_feature_order(artifacts):
    run, checkpoint, metadata, _, _ = artifacts
    pd.DataFrame({"column": metadata["predictor_columns"][::-1]}).to_csv(
        checkpoint / "feature_columns.csv", index=False)
    with pytest.raises(TrainingContractError, match="manifests"):
        scoring.predict_fen(run, chess.STARTING_FEN)
    (checkpoint / metadata["checkpoint_file"]).write_bytes(b"broken")
    with pytest.raises(TrainingContractError, match="corrupt"):
        search(artifacts)


def test_batches_split_isolation_ties_and_provenance(artifacts, monkeypatch):
    run, _, metadata, _, _ = artifacts
    Path(metadata["source"]["path"]).unlink()
    sizes = []
    original = scoring._score_loaded
    def score(models, features, threads):
        sizes.append(len(features))
        return original(models, features, threads)
    monkeypatch.setattr(scoring, "BATCH_ROWS", 3)
    monkeypatch.setattr(scoring, "_score_loaded", score)
    output, summary = search(artifacts)
    overall = pd.read_csv(output / "top_high_risk_fens.csv")
    assert sizes == [3, 1]
    assert overall.game_id.tolist() == [11, 11, 12, 12]
    assert overall.pre_fen.duplicated().any()
    assert summary["eligible_positions"] == 10
    assert summary["searched_positions"] == 4
    assert summary["selected_game_ids"] == [11, 12]
    assert summary["evaluation_partition"] == "inner_validation"
    assert summary["split_sha256"] == sha256_file(run / "split_game_ids.csv")
    assert summary["probability_semantics"]
    per_band = pd.read_csv(output / "top_high_risk_fens_by_band.csv")
    assert per_band.groupby("ranked_category").size().tolist() == [4] * 4


def test_overall_and_per_band_top_n(artifacts, monkeypatch):
    run, checkpoint, _, _, config = artifacts
    probabilities = np.array([[.1, .6, .1, .1, .1], [.1, .2, .1, .5, .1],
                              [.1, .6, .1, .1, .1], [.05, .05, .05, .05, .8]])
    monkeypatch.setattr(scoring, "_score_loaded", lambda *_: (np.zeros(4), probabilities))
    output, _ = scoring.search_checkpoint(run, checkpoint, split="test", top_n=2,
                                          max_games=2, output_root=config.paths.fen_search_dir)
    overall = pd.read_csv(output / "top_high_risk_fens.csv")
    assert overall.game_id.tolist() == [12, 11]
    assert overall.max_error_category.tolist() == ["severe_blunder", "inaccuracy"]
    per_band = pd.read_csv(output / "top_high_risk_fens_by_band.csv")
    assert per_band.groupby("ranked_category").size().tolist() == [2] * 4
    assert per_band.loc[per_band.ranked_category == "blunder", "game_id"].tolist() == [11, 11]


@pytest.mark.parametrize("mutation", ["unmanifested", "fractional", "overlap", "identity", "empty"])
def test_bad_split(artifacts, mutation):
    run, _, _, _, _ = artifacts
    path = run / "split_game_ids.csv"
    assignment = pd.read_csv(path)
    if mutation == "fractional":
        assignment["game_id"] = assignment.game_id.astype(float)
        assignment.loc[0, "game_id"] = 1.5
    elif mutation == "overlap":
        assignment.loc[10, "game_id"] = 1
    else:
        assignment.loc[10:, "preassigned_data_split"] = "train"
    assignment.to_csv(path, index=False)
    seal(run)
    if mutation == "unmanifested":
        manifest = json.loads((run / "artifact_manifest.json").read_text())
        del manifest["split_game_ids.csv"]
        write_json(run / "artifact_manifest.json", manifest)
    if mutation == "empty":
        training = json.loads((run / "training_config.json").read_text())
        training["identities"]["split"] = fingerprint({"games": assignment.to_dict("records")})
        write_json(run / "training_config.json", training)
        seal(run)
    with pytest.raises(TrainingContractError):
        search(artifacts)


def test_missing_model_artifact_cli_error(artifacts, capsys):
    run, _, _, _, _ = artifacts
    (run / "completion.json").unlink()
    assert main(["predict-fen", "--model-run", str(run), "--fen", chess.STARTING_FEN]) == 2
    assert "Cannot load saved model" in capsys.readouterr().err


def test_predict_ignores_current_config(artifacts, capsys):
    run, _, _, _, _ = artifacts
    assert main(["--config", "nonexistent.toml", "predict-fen", "--model-run", str(run),
                 "--fen", chess.STARTING_FEN, "--format", "json"]) == 0
    assert len(json.loads(capsys.readouterr().out)["bands"]) == 5


def test_text_output_has_ranges_and_probability_semantics(artifacts, capsys):
    run, _, _, _, _ = artifacts
    assert main(["predict-fen", "--model-run", str(run), "--fen", chess.STARTING_FEN]) == 0
    text = capsys.readouterr().out
    assert "five mutually exclusive multiclass probabilities" in text
    assert "CPL pawns < 0.3" in text
    assert "CPL pawns >= 5.0" in text


def test_empty_manifest_cli_error(artifacts, capsys):
    run, checkpoint, _, _, _ = artifacts
    (checkpoint / "feature_columns.csv").write_text("")
    assert main(["predict-fen", "--model-run", str(run), "--fen", chess.STARTING_FEN]) == 2
    assert "Cannot read CSV artifact" in capsys.readouterr().err


def test_search_reuses_existing_features_after_extractor_change(artifacts, monkeypatch):
    run, _, _, _, _ = artifacts
    monkeypatch.setattr("chess_complexity.checkpoints.extractor_identity", lambda: {"changed": True})
    with pytest.raises(TrainingContractError, match="extractor"):
        scoring.predict_fen(run, chess.STARTING_FEN)
    assert search(artifacts)[1]["searched_games"] == 2


def test_prediction_order_and_invalid_values(artifacts):
    run, _, metadata, frame, _ = artifacts
    models, _ = scoring._load_run(run)
    features = frame[metadata["predictor_columns"]].iloc[:2].copy()
    with pytest.raises(TrainingContractError, match="order"):
        scoring._score_loaded(models, features.iloc[:, ::-1], 1)
    features.iloc[0, 0] = np.inf
    with pytest.raises(TrainingContractError, match="infinite"):
        scoring._score_loaded(models, features, 1)


def test_failed_output_keeps_evidence(artifacts, monkeypatch):
    _, _, _, _, config = artifacts
    original = pd.DataFrame.to_csv
    def write(self, path, *args, **kwargs):
        if Path(path).name == "top_high_risk_fens_by_band.csv":
            raise OSError("simulated output failure")
        return original(self, path, *args, **kwargs)
    monkeypatch.setattr(pd.DataFrame, "to_csv", write)
    with pytest.raises(OSError, match="simulated"):
        search(artifacts)
    directories = list(config.paths.fen_search_dir.iterdir())
    assert len(directories) == 1
    assert directories[0].name.endswith(".tmp")
    assert json.loads((directories[0] / "completion.json").read_text())["status"] == "failed"


@pytest.mark.parametrize("mutation", ["duplicate", "alias", "missing"])
def test_checkpoint_game_contract(artifacts, mutation):
    run, checkpoint, metadata, frame, _ = artifacts
    if mutation == "duplicate":
        frame = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    elif mutation == "alias":
        frame.loc[frame.game_id == 11, "source_game_id"] = frame.source_game_id.iloc[0]
    else:
        frame = frame.loc[frame.game_id != 11]
    artifact = checkpoint / metadata["checkpoint_file"]
    frame.to_pickle(artifact)
    metadata["checkpoint_sha256"] = sha256_file(artifact)
    write_json(checkpoint / "checkpoint_metadata.json", metadata)
    training = json.loads((run / "training_config.json").read_text())
    training["checkpoint"]["sha256"] = metadata["checkpoint_sha256"]
    write_json(run / "training_config.json", training)
    seal(run)
    with pytest.raises(TrainingContractError, match="duplicate|aliased|every game"):
        search(artifacts)

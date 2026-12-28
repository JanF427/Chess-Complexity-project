"""Regression tests for saved-artifact safety and end-to-end SHAP reporting."""

import json
import multiprocessing
import time
from dataclasses import asdict, replace
from types import SimpleNamespace

import chess
import joblib
import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator

from chess_complexity.checkpoints import METADATA_NAME, fingerprint, sha256_file
from chess_complexity.config import load_config
from chess_complexity.modeling.training import TrainingContractError, _run_worker, assign_splits
from chess_complexity.reporting import shap as reporting


def _seal(run):
    manifest = {p.name: sha256_file(p) for p in run.iterdir() if p.name != "artifact_manifest.json"}
    (run / "artifact_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


@pytest.fixture
def saved_runs(tmp_path):
    config = load_config("configs/default_original.toml")
    config = replace(config, sample_games=5, paths=replace(config.paths, project_root=tmp_path,
                     results_dir=tmp_path / "results", model_runs_dir=tmp_path / "results" / "models",
                     fen_search_dir=tmp_path / "results" / "fens", logs_dir=tmp_path / "results" / "logs"),
                     split=replace(config.split, train_games=3, calibration_games=1, test_games=1))
    rng = np.random.default_rng(4)
    n = 300
    labels = np.tile(np.arange(5), 60)
    frame = pd.DataFrame({
        "game_id": np.repeat(np.arange(5), 60), "source_game_id": np.repeat([f"game{i}" for i in range(5)], 60),
        "ply_number": np.tile(np.arange(60), 5), "pre_fen": chess.STARTING_FEN, "MoveUCI": "e2e4",
        "raw_cpl": np.array([.1, .5, 1.5, 3., 6.])[labels],
        "a": labels + rng.normal(0, .2, n), "b": rng.normal(size=n),
    })
    frame.loc[frame.index % 7 == 0, "b"] = np.nan
    columns = ["a", "b"]
    classes = [band.name for band in config.targets.bands]
    outer = assign_splits(frame[["game_id", "source_game_id"]].drop_duplicates(), config)
    outer = outer[["game_id", "preassigned_data_split"]].sort_values("game_id")
    inner = pd.DataFrame({"game_id": sorted(outer.loc[outer.preassigned_data_split == "train", "game_id"]),
                          "preassigned_data_split": ["train", "calibration", "test"]})
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / METADATA_NAME).write_text(json.dumps({"checkpoint_sha256": "checkpoint", "predictor_columns": columns}))
    runs = []
    for seed, name in enumerate(["cfo", "random"]):
        run = tmp_path / name
        run.mkdir()
        train = frame.game_id.eq(inner.loc[inner.preassigned_data_split == "train", "game_id"].iloc[0])
        calibration = frame.game_id.eq(inner.loc[inner.preassigned_data_split == "calibration", "game_id"].iloc[0])
        reg = LGBMRegressor(n_estimators=4, num_leaves=4, min_child_samples=2, n_jobs=2, verbosity=-1, random_state=seed)
        raw = LGBMClassifier(n_estimators=4, num_leaves=4, min_child_samples=2, n_jobs=2, verbosity=-1, random_state=seed)
        reg.fit(frame.loc[train, columns], np.log1p(frame.loc[train, "raw_cpl"]))
        raw.fit(frame.loc[train, columns], labels[train])
        calibrated = CalibratedClassifierCV(FrozenEstimator(raw), method="sigmoid")
        calibrated.fit(frame.loc[calibration, columns], labels[calibration])
        for filename, model in [("regression_model.joblib", reg), ("classification_raw_model.joblib", raw),
                                ("classification_calibrated_model.joblib", calibrated)]:
            joblib.dump(model, run / filename)
        pd.DataFrame({"column": columns}).to_csv(run / "feature_columns.csv", index=False)
        inner.to_csv(run / "split_game_ids.csv", index=False)
        (run / "class_order.json").write_text(json.dumps(classes))
        (run / "completion.json").write_text(json.dumps({"status": "complete"}))
        metadata = {
            "model_family": "lightgbm", "classification_strategy": "multiclass", "evaluation_partition": "inner_validation",
            "checkpoint": {"sha256": "checkpoint"}, "feature_count": 2, "class_order": classes,
            "target": asdict(config.targets), "identities": {
                "checkpoint": {"sha256": "checkpoint"}, "feature_order": fingerprint({"columns": columns}),
                "target": fingerprint(asdict(config.targets)), "split": fingerprint({"games": inner.to_dict("records")}),
                "outer_split": fingerprint({"games": outer.to_dict("records")}),
            },
        }
        (run / "training_config.json").write_text(json.dumps(metadata))
        _seal(run)
        runs.append(run)
    return tuple(runs), checkpoint, frame, config


def _inline_worker(target, args, deadline):
    messages = []
    target(*args, SimpleNamespace(put=messages.append))
    return messages[-1]


def test_synthetic_report_reconstructs_missing_values_and_all_five_classes(saved_runs, monkeypatch):
    runs, checkpoint, frame, config = saved_runs
    loads = []
    monkeypatch.setattr(reporting, "load_checkpoint", lambda *_: loads.append(1) or frame.copy())
    monkeypatch.setattr(reporting, "_run_worker", _inline_worker)
    directory = reporting.explain_models(runs, checkpoint, config, sample_size=60, worker_threads=1)
    assert loads == [1]
    assert json.loads((directory / "completion.json").read_text())["status"] == "complete"
    assert len(pd.read_csv(directory / "local_examples.csv")) == 10
    assert len(pd.read_csv(directory / "local_contributions.csv")) == 10 * 2 * 6 * 2
    assert len(list((directory / "boards").glob("*.svg"))) == 10
    assert len(list((directory / "charts").glob("*.png"))) == 64
    assert "_direction.png" in (directory / "report.html").read_text(encoding="utf-8")
    assert pd.read_csv(directory / "sampled_features.csv").b.isna().any()
    for path in directory.glob("*_shap_values.npz"):
        with np.load(path) as values:
            assert values["classification_values"].shape == (60, 2, 5)
            scores = values["classification_base"] + values["classification_values"].sum(1)
            np.testing.assert_allclose(scores, values["raw_scores"], rtol=1e-6, atol=1e-8)
            np.testing.assert_allclose(reporting._softmax(scores), values["raw_probabilities"], rtol=1e-6, atol=1e-8)
    assert not list(directory.parent.glob(".shap-*"))


def test_single_maia_report_uses_sealed_cache_and_preserves_feature_order(saved_runs, monkeypatch, tmp_path):
    from chess_complexity.maia import extension as ext
    from chess_complexity.maia.adapter import upstream_pin
    from chess_complexity.maia.features import EXTENSION_COLUMNS, KEYS

    runs, checkpoint, frame, config = saved_runs
    run = runs[0]
    base_columns = ["a", "b"]
    columns = base_columns + EXTENSION_COLUMNS
    rng = np.random.default_rng(19)
    extra = pd.DataFrame(rng.normal(size=(len(frame), len(EXTENSION_COLUMNS))), columns=EXTENSION_COLUMNS)
    extra.loc[::7, "own_pre_move_clock_seconds"] = np.nan
    augmented = pd.concat([frame, extra], axis=1)
    labels = reporting._class_labels(frame.raw_cpl, config)
    split = pd.read_csv(run / "split_game_ids.csv")
    train = frame.game_id.isin(split.loc[split.preassigned_data_split == "train", "game_id"])
    calibration = frame.game_id.isin(split.loc[split.preassigned_data_split == "calibration", "game_id"])
    reg = LGBMRegressor(n_estimators=4, num_leaves=4, min_child_samples=2, n_jobs=1, verbosity=-1)
    raw = LGBMClassifier(n_estimators=4, num_leaves=4, min_child_samples=2, n_jobs=1, verbosity=-1)
    reg.fit(augmented.loc[train, columns], np.log1p(frame.loc[train, "raw_cpl"]))
    raw.fit(augmented.loc[train, columns], labels[train])
    calibrated = CalibratedClassifierCV(FrozenEstimator(raw), method="sigmoid")
    calibrated.fit(augmented.loc[calibration, columns], labels[calibration])
    for name, model in [("regression_model.joblib", reg), ("classification_raw_model.joblib", raw),
                        ("classification_calibrated_model.joblib", calibrated)]:
        joblib.dump(model, run / name)
    pd.DataFrame({"column": columns}).to_csv(run / "feature_columns.csv", index=False)
    parent = json.loads((checkpoint / METADATA_NAME).read_text())
    parent["extraction_fingerprint"] = "synthetic"
    (checkpoint / METADATA_NAME).write_text(json.dumps(parent))
    cache = tmp_path / "relocated-cache"
    cache.mkdir()
    context = frame[KEYS]
    context.to_pickle(cache / "context.pkl")
    ext.write_json(cache / "identity.json", {
        "parent_sha256": parent["checkpoint_sha256"], "parent_extraction_fingerprint": "synthetic",
        "settings": ext.extraction_settings(), "upstream": upstream_pin(),
        "keys": ext.key_digest(context), "row_count": len(context), "batch_size": len(context),
    })
    pd.to_pickle({"features": augmented[KEYS + EXTENSION_COLUMNS], "moves": [None] * len(frame)},
                 cache / "batch_000000.pkl")
    ext.write_json(cache / "batch_000000.json", {
        "sha256": sha256_file(cache / "batch_000000.pkl"), "keys": ext.key_digest(context),
    })
    ext.write_json(cache / "completion.json", {
        "status": "complete", "files": {p.name: sha256_file(p) for p in cache.iterdir()},
    })
    metadata = json.loads((run / "training_config.json").read_text())
    metadata["feature_count"] = len(columns)
    metadata["tuning"] = None
    metadata["identities"]["feature_order"] = fingerprint({"columns": columns})
    metadata["identities"]["feature_extension"] = {
        "path": str(tmp_path / "old-cache"), "columns": EXTENSION_COLUMNS,
        "settings": ext.extraction_settings(), "dependency": {"upstream": upstream_pin()},
        "seal_sha256": sha256_file(cache / "completion.json"),
    }
    (run / "training_config.json").write_text(json.dumps(metadata))
    _seal(run)
    monkeypatch.setattr(reporting, "load_checkpoint", lambda *_: frame.copy())
    monkeypatch.setattr(reporting, "_run_worker", _inline_worker)
    for name in ("_global_chart", "_direction_chart", "_local_chart"):
        monkeypatch.setattr(reporting, name, lambda *args: None)
    directory = reporting.explain_models((run,), checkpoint, config, sample_size=60,
                                         worker_threads=1, feature_extension=cache)
    sampled = pd.read_csv(directory / "sampled_features.csv")
    expected = augmented.set_index(KEYS).loc[pd.MultiIndex.from_frame(sampled[KEYS]), columns]
    np.testing.assert_allclose(sampled[columns], expected, equal_nan=True)
    assert sampled.columns.tolist() == KEYS + columns
    assert pd.read_csv(directory / "model_comparison.csv").empty
    assert json.loads((directory / "verification.json").read_text())[run.name]["status"] == "passed"
    provenance = json.loads((directory / "provenance.json").read_text())
    assert provenance["feature_extension"] == str(cache.resolve())
    assert provenance["feature_order"] == columns
    assert "Single-model explanation" in (directory / "report.html").read_text(encoding="utf-8")
    assert len(pd.read_csv(directory / "local_contributions.csv")) == 10 * 6 * len(columns)
    # A corrupt completed cache must fail before explanations are generated.
    with (cache / "batch_000000.pkl").open("ab") as artifact:
        artifact.write(b"corrupt")
    with pytest.raises(TrainingContractError, match="seal is corrupt"):
        reporting.explain_models((run,), checkpoint, config, sample_size=60,
                                 worker_threads=1, feature_extension=cache)


@pytest.mark.parametrize("corruption", ["hash", "split", "outer", "target", "classes", "feature_order"])
def test_rejects_corrupt_or_inconsistent_saved_artifacts(saved_runs, corruption):
    runs, checkpoint, frame, config = saved_runs
    run = runs[1]
    metadata_path = run / "training_config.json"
    metadata = json.loads(metadata_path.read_text())
    if corruption in {"hash", "target"}:
        metadata["target"]["regression_cpl_cap_pawns"] = 20
    elif corruption == "outer":
        metadata["identities"]["outer_split"] = "incorrect"
    elif corruption == "split":
        split = pd.read_csv(run / "split_game_ids.csv")
        split["preassigned_data_split"] = split.preassigned_data_split.iloc[::-1].to_numpy()
        split.to_csv(run / "split_game_ids.csv", index=False)
    elif corruption == "classes":
        metadata["class_order"] = metadata["class_order"][::-1]
    else:
        (checkpoint / METADATA_NAME).write_text(json.dumps({"checkpoint_sha256": "checkpoint", "predictor_columns": ["b", "a"]}))
    metadata_path.write_text(json.dumps(metadata))
    if corruption != "hash":
        _seal(run)
    with pytest.raises(TrainingContractError):
        reporting._validate_runs(runs, checkpoint, frame, config)


def test_outer_holdout_injection_rejected_even_when_both_inner_hashes_match(saved_runs):
    runs, checkpoint, frame, config = saved_runs
    inner = pd.read_csv(runs[0] / "split_game_ids.csv")
    holdout = next(iter(set(frame.game_id) - set(inner.game_id)))
    inner.loc[inner.preassigned_data_split == "test", "game_id"] = holdout
    inner = inner.sort_values("game_id")
    for run in runs:
        inner.to_csv(run / "split_game_ids.csv", index=False)
        path = run / "training_config.json"
        metadata = json.loads(path.read_text())
        metadata["identities"]["split"] = fingerprint({"games": inner.to_dict("records")})
        path.write_text(json.dumps(metadata))
        _seal(run)
    with pytest.raises(TrainingContractError, match="outer training"):
        reporting._validate_runs(runs, checkpoint, frame, config)


def test_thread_override_reaches_native_and_calibrated_models(saved_runs):
    runs, checkpoint, frame, config = saved_runs
    models, *_ = reporting._validate_runs(runs, checkpoint, frame, config)
    for name in ["regression", "raw_classifier", "calibrated"]:
        model = models[0][name]
        reporting._set_threads(model, 1)
        if name == "calibrated":
            model = model.calibrated_classifiers_[0].estimator.estimator
        assert model.n_jobs == 1
        assert model.booster_.params["num_threads"] == 1


def _stuck_worker(result):
    time.sleep(30)


def test_deadline_kills_worker_and_leaves_no_child():
    before = {p.pid for p in multiprocessing.active_children()}
    started = time.monotonic()
    result = _run_worker(_stuck_worker, (), started + .5)
    assert result["status"] == "timed_out"
    assert time.monotonic() - started < 10
    assert {p.pid for p in multiprocessing.active_children()} == before


def test_report_timeout_preserves_partial_evidence(saved_runs, monkeypatch):
    runs, checkpoint, frame, config = saved_runs
    monkeypatch.setattr(reporting, "load_checkpoint", lambda *_: frame.copy())
    monkeypatch.setattr(reporting, "_run_worker", _inline_worker)
    def expire(*args, **kwargs):
        raise reporting.ExplanationTimeout("report generation exceeded deadline")
    monkeypatch.setattr(reporting, "_write_report", expire)
    # Generate enough content to prove the parent retains real partial files.
    monkeypatch.setattr(reporting, "_global_chart", lambda *args: None)
    monkeypatch.setattr(reporting, "_direction_chart", lambda *args: None)
    monkeypatch.setattr(reporting, "_local_chart", lambda *args: None)
    with pytest.raises(TrainingContractError, match="Partial evidence"):
        reporting.explain_models(runs, checkpoint, config, sample_size=60, worker_threads=1)
    root = config.paths.results_dir / "explanations"
    failed, = root.glob("*timed_out")
    assert json.loads((failed / "completion.json").read_text())["status"] == "timed_out"
    assert (failed / "sampled_positions.csv").is_file()
    assert not list(root.glob(".shap-*"))


def test_sampling_stable_under_input_reordering_and_rank_ties(saved_runs):
    runs, checkpoint, frame, config = saved_runs
    _, columns, _, split = reporting._validate_runs(runs, checkpoint, frame, config)
    first = reporting._sample_rows(frame, split, columns, config, 30, 46)
    second = reporting._sample_rows(frame.sample(frac=1, random_state=9), split, columns, config, 30, 46)
    pd.testing.assert_frame_equal(first, second)
    table = reporting._global_table(np.zeros((3, 2)), pd.DataFrame({"a": [1, 2, 3], "b": [3, 2, 1]}), "log_cpl", "model")
    assert table["rank"].tolist() == [1.5, 1.5]
    assert table.direction.tolist() == ["direction unavailable"] * 2


def test_cli_does_not_import_optional_shap_for_status():
    import subprocess
    import sys
    code = "from chess_complexity.cli import main; import sys; assert 'shap' not in sys.modules; main(['workflow-status'])"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30, check=False)
    assert result.returncode == 0, result.stderr


def test_example_ties_are_broken_by_key_and_worst_row_is_distinct():
    sample = pd.DataFrame({"game_id": [2, 1, 3], "ply_number": [1, 1, 1],
                           "observed_class": [0, 0, 0], "raw_cpl": [.1, .1, .1]})
    examples = reporting._select_examples(sample, np.ones(3), ["accurate"])
    assert examples.game_id.tolist() == [1, 2]
    assert examples.example_kind.tolist() == ["near_band_median", "largest_mean_classification_log_loss"]


def test_duplicate_run_and_nonfinite_cpl_are_rejected(saved_runs):
    runs, checkpoint, _, config = saved_runs
    with pytest.raises(TrainingContractError, match="distinct"):
        reporting.explain_models((runs[0], runs[0]), checkpoint, config)
    with pytest.raises(TrainingContractError, match="nonfinite"):
        reporting._class_labels(pd.Series([float("inf")]), config)

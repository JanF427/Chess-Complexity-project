"""Historical predictors must agree for training, checkpoint search and supplied FENs."""

import json
from dataclasses import replace

import chess
import numpy as np
import pandas as pd
import pytest
from test_training_features import inputs  # noqa: F401 - shared synthetic checkpoint fixture

from chess_complexity.checkpoints import effective_extraction_config
from chess_complexity.config import (
    ConfigError, HistoryConfig, TrainingFeatures, load_config, validate_config,
)
from chess_complexity.features.fen import extract_fen_features, fen_feature_group_columns
from chess_complexity.inference import scoring
from chess_complexity.modeling.history import HistoryPlan
from chess_complexity.modeling.training import TrainingContractError, prepare_training, train_checkpoint


def test_config_and_extraction_compatibility(tmp_path):
    base = load_config()
    assert not base.training_features.use_history
    settings = base.source_file.read_text(encoding="utf-8").replace("use_history = false", "use_history = true")
    path = tmp_path / "with-history.toml"
    path.write_text(settings, encoding="utf-8")
    enabled = load_config(path)
    assert enabled.training_features.use_history
    assert list(enabled.history.offsets) == [1, 2, 3, 4, 5]
    assert effective_extraction_config(base) == effective_extraction_config(enabled)
    with pytest.raises(ConfigError, match="missing from extraction"):
        validate_config(replace(enabled, features=replace(base.features, fen_feature_groups=("mobility",))))
    with pytest.raises(ConfigError, match="use_fen"):
        validate_config(replace(enabled, features=replace(base.features, use_fen=False)))


@pytest.mark.parametrize("settings", [
    {"previous_positions": value} for value in (True, 0, -2, 1.5, "3")
] + [
    {"same_player_only": "false"}, {"use_all_features": 1}, {"feature_groups": ["mobility"]},
] + [
    {"historical_fen_feature_groups": group}
    for group in ([], "mobility", ["raw_cpl"], ["mobility", "mobility"])
])
def test_invalid_history_config(settings):
    with pytest.raises(ConfigError):
        HistoryConfig.from_dict(settings)


def test_exact_ply_lookup_preserves_gaps_game_boundaries_and_sample_order():
    settings = HistoryConfig(previous_positions=2, historical_fen_feature_groups=("game_progress",))
    columns = fen_feature_group_columns(["game_progress"])["game_progress"]
    plan = HistoryPlan.build(settings, columns)
    source = pd.DataFrame({
        "game_id": [2, 1, 1, 2, 1], "ply_number": [9, 6, 8, 8, 9],
        "raw_cpl": [90] * 5, "MoveUCI": ["a1a2"] * 5,
        **{name: [29, 16, 18, 28, 19] for name in columns},
    })
    # The sample excludes earlier positions, as in SHAP and filtered training.
    sample = source.iloc[[4, 2, 0, 3]]
    attached = plan.attach(sample, source)
    assert list(attached.index) == list(sample.index)
    assert list(attached.prev_1_available) == [1, 0, 1, 0]
    assert list(attached.prev_2_available) == [0, 1, 0, 0]
    np.testing.assert_allclose(attached.prev_1_ply_from_fen_feature, [18, np.nan, 28, np.nan])
    np.testing.assert_allclose(attached.prev_2_ply_from_fen_feature, [np.nan, 16, np.nan, np.nan])
    assert not any("cpl" in name or "MoveUCI" in name for name in plan.columns)
    with pytest.raises(ValueError, match="unique"):
        plan.attach(sample, pd.concat([source, source]))


@pytest.mark.parametrize("same_player", [False, True])
def test_board_history_matches_checkpoint_for_both_perspectives(same_player):
    settings = HistoryConfig(previous_positions=5, same_player_only=same_player,
                             historical_fen_feature_groups=("mobility", "game_progress"))
    names = settings.historical_fen_feature_groups
    columns = [c for group in fen_feature_group_columns(names).values() for c in group]
    plan = HistoryPlan.build(settings, columns)
    board = chess.Board()
    fens = [board.fen()]
    for san in ("e4", "e5", "Nf3", "Nc6", "Bb5", "a6", "Ba4", "Nf6", "O-O", "Be7"):
        board.push_san(san)
        fens.append(board.fen())
    source = pd.DataFrame([extract_fen_features(fen, dict.fromkeys(names, True)) for fen in fens])
    source["game_id"] = 1
    source["ply_number"] = range(len(source))
    expected = plan.attach(source.iloc[[-1]], source)
    result, missing = plan.for_position(fens[-1], fens[:-1])
    assert missing == []
    assert list(result) == plan.columns
    np.testing.assert_allclose(result, expected[plan.columns])
    offsets = [2, 4, 6, 8, 10] if same_player else [1, 2, 3, 4, 5]
    for offset in offsets:
        assert result[f"prev_{offset}_ply_from_fen_feature"].iat[0] == 10 - offset
    early, missing = plan.for_position(fens[1], fens[:1])
    assert missing == [n for n in offsets if n > 1]
    assert early.prev_2_available.iat[0] == 0
    assert pd.isna(early.prev_2_ply_from_fen_feature.iat[0])
    with pytest.raises(ValueError, match="consecutive"):
        plan.for_position(fens[3], fens[:2])


def test_history_only_and_all_features_use_existing_checkpoint(inputs):
    base, checkpoint, split, _ = inputs
    config = replace(
        base, training_features=TrainingFeatures(use_fen=False, use_history=True),
        history=HistoryConfig(previous_positions=1, use_all_features=True,
                              historical_fen_feature_groups=()),
    )
    prepared = prepare_training(checkpoint, config, split)
    original = pd.read_csv(checkpoint / "feature_columns.csv").column.tolist()
    assert prepared.predictors == ["prev_1_available", *[f"prev_1_{col}" for col in original]]
    assert len(prepared.predictors) == 319
    assert prepared.frame.groupby("game_id").prev_1_available.first().eq(0).all()


def test_default_history_lightgbm_roundtrip(inputs):
    pytest.importorskip("lightgbm")
    base, checkpoint, split, _ = inputs
    config = replace(base, training_features=TrainingFeatures(use_history=True))
    run = train_checkpoint(checkpoint, config, split_file=split, model_family="lightgbm")
    columns = pd.read_csv(run / "feature_columns.csv").column.tolist()
    assert len(columns) == 318 + 5 * (106 + 1)
    assert [c for c in columns if c.endswith("_available")] == [
        f"prev_{i}_available" for i in range(1, 6)
    ]
    board = chess.Board()
    previous = []
    for san in ("e4", "e5", "Nf3", "Nc6", "Bb5"):
        previous.append(board.fen())
        board.push_san(san)
    result = scoring.predict_fen(run, board.fen(), preceding_fens=previous)
    assert result["feature_columns"] == columns
    assert result["history"]["missing_ply_offsets"] == []
    assert sum(band["probability"] for band in result["bands"]) == pytest.approx(1.0)


def test_saved_history_matches_training_search_and_single_fen(inputs, monkeypatch):
    base, checkpoint, split, cache = inputs
    config = replace(
        base, training_features=TrainingFeatures(use_history=True, use_maia=False, use_clock=False),
        history=HistoryConfig(previous_positions=2, same_player_only=True,
                              historical_fen_feature_groups=("game_progress", "mobility")),
    )
    prepared = prepare_training(checkpoint, config, split, feature_extension=cache)
    run = train_checkpoint(checkpoint, config, split_file=split, feature_extension=cache, model_family="dummy")
    saved = json.loads((run / "training_config.json").read_text())
    assert saved["identities"]["history"]["same_player_only"] is True
    assert pd.read_csv(run / "feature_columns.csv").column.tolist() == prepared.predictors
    expected = prepared.frame.loc[prepared.frame.game_id == 3]
    seen = []
    score = scoring._score_with_metadata

    def capture(models, features, training):
        assert list(features) == prepared.predictors
        seen.append(features.copy())
        return score(models, features, training)

    monkeypatch.setattr(scoring, "_score_with_metadata", capture)
    monkeypatch.setattr(scoring, "BATCH_ROWS", 1)
    scoring.search_checkpoint(run, checkpoint, split="test", max_games=1, top_n=5,
                              output_root=config.paths.fen_search_dir)
    np.testing.assert_allclose(pd.concat(seen), expected[prepared.predictors])
    last = expected.iloc[-1]
    result = scoring.predict_fen(
        run, last.pre_fen, preceding_fens=expected.pre_fen.tolist()[:-1],
        mover_rating=last.mover_rating, opponent_rating=last.opponent_rating,
    )
    assert result["history"]["missing_ply_offsets"] == []
    np.testing.assert_allclose(seen[-1], expected[prepared.predictors].tail(1))
    saved["identities"]["history"]["same_player_only"] = False
    with pytest.raises(TrainingContractError, match="historical feature order"):
        scoring.model_feature_contract(
            checkpoint, saved, pd.read_csv(checkpoint / "feature_columns.csv").column.tolist(),
            prepared.predictors,
        )

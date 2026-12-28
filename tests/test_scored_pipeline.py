"""Scored export integration with game splits, pre-move context and training."""

import csv
import json
from dataclasses import replace
from itertools import islice

import chess
import pandas as pd
import pytest

from chess_complexity.checkpoints import (
    MANIFEST_NAME, CheckpointCompatibilityError, create_checkpoint, load_checkpoint,
)
from chess_complexity.config import ConfigError, HistoryConfig, TrainingFeatures, load_config, validate_config
from chess_complexity.data.pipeline import DatasetValidationError, reconstruct_pre_move_positions
from chess_complexity.data.process_maia_stockfish import build_fieldnames
from chess_complexity.data.scored import ELIGIBLE, SOURCE_SPLIT, add_ratings, load_scored
from chess_complexity.modeling.training import (
    SPLIT_COLUMN,
    TrainingContractError,
    _apply_training_row_selector,
    assign_splits,
    prepare_training,
)


def _game(game):
    board = chess.Board()
    for ply, played in enumerate(("e2e4", "e7e5", "g1f3", "b8c6"), 2):
        pre = board.fen() if ply > 2 else ""
        status = "ok" if pre else "missing_pre_fen"
        failed = (game, ply) == (3, 3)
        candidates = [move.uci() for move in islice(board.legal_moves, 5)]
        board.push_uci(played)
        row = dict(
            GameNum=game, GameID=f"game-{game}", TimeControl="180+0", WhiteElo=1800, BlackElo=2100,
            MoveNumber=ply // 2, Player="b" if ply % 2 else "w", MoveUCI=played,
            FEN=board.fen(), Eval=99, CPL=0.1, Clock=f"0:02:{56 - ply}", SearchTimeSec=0.5,
            Eval_Var1=88, pre_fen=pre, ply_number=ply,
            preassigned_data_split="test" if game == 1 else "train",
            maia_status=status, maia_move_count=int(bool(pre)), maia_retained_mass=0.96 if pre else "",
            maia_omitted_mass=0.04 if pre else "", stockfish_status="failed" if failed else status,
            sf_engine_version="Stockfish 18", sf_engine_sha256="a" * 64, sf_limit_type="depth",
            sf_limit_value=18, sf_threads=1, sf_hash_mb=256,
        )
        if pre:
            row.update(maia_move_1=candidates[0], maia_probability_1=0.96)
        if pre and not failed:
            row.update(maia_score_type_1="cp", maia_score_value_1=100,
                       played_score_type="cp", played_score_value=-9999)
            for rank, move in enumerate(candidates, 1):
                row[f"sf_top_move_{rank}"] = move
                row[f"sf_top_score_type_{rank}"] = "cp"
                row[f"sf_top_score_value_{rank}"] = 110 - 10 * rank
        yield row


@pytest.fixture
def scored(tmp_path):
    records = [row for game in range(1, 5) for row in _game(game)]
    source = tmp_path / "scored.csv"
    original = list(records[0])[:21] + [
        f"maia_{field}_{n}" for n in range(1, 58) for field in ("move", "probability")
    ]
    with source.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=build_fieldnames(original))
        writer.writeheader()
        writer.writerows(records)
    base = load_config()
    return replace(
        base, source_format="maia_stockfish", sample_games=4, sample_games_randomly=False, chunk_rows=3,
        paths=replace(base.paths, project_root=tmp_path, data_csv=source, results_dir=tmp_path / "results",
                      model_runs_dir=tmp_path / "models", fen_search_dir=tmp_path / "search",
                      logs_dir=tmp_path / "logs"),
        split=replace(base.split, train_games=2, calibration_games=1, test_games=1),
        runtime=replace(base.runtime, worker_threads=1),
        features=replace(base.features, fen_feature_groups=("game_progress",), use_clock=True,
                         use_ratings=True, use_eval_stats=True, use_maia=True, use_maia_stockfish=True),
        training_features=TrainingFeatures(use_history=True),
        history=HistoryConfig(previous_positions=1, historical_fen_feature_groups=("game_progress",)),
    )


def test_scored_export_retains_context_without_exposing_outcomes(scored):
    raw, groups, details = load_scored(scored, games=4, random_sample=False, progress=None)
    assert (details["source_rows"], details["missing_pre_fen"]) == (16, 4)
    assert (details["failed"], details["scored"]) == (1, 11)
    assert not {"Eval", "Eval_Var1", "played_score_value", SPLIT_COLUMN}.intersection(raw.columns)
    frame, _ = reconstruct_pre_move_positions(raw, use_clock=True)
    add_ratings(frame)
    game = frame.loc[frame.GameNum == 3].set_index("ply_number")
    assert game.loc[3, "pre_fen"] == next(_game(3))["FEN"]
    assert not game.loc[3, ELIGIBLE]
    assert game.loc[3, groups["maia_stockfish"]].isna().all()
    assert game.loc[4, "own_pre_move_clock_seconds"] == 174
    assert game.loc[5, "own_pre_move_clock_seconds"] == 173
    assert game.loc[5, "mover_rating"] == 2100 and game.loc[5, "rating_difference"] == 300
    assert game.loc[5, "best_eval"] == 1.0
    assert game.loc[5, "maia_sf_probability_accurate"] == pytest.approx(0.96)
    eligible = _apply_training_row_selector(frame, scored)
    assert len(eligible) == 11 and eligible[ELIGIBLE].all()


def test_scored_checkpoint_keeps_fixed_test_and_failed_ply_history(scored, tmp_path):
    checkpoint = create_checkpoint(scored)
    prepared = prepare_training(checkpoint, scored, require_classes=False)
    frame = prepared.frame
    assert len(frame) == 11
    following = frame.loc[(frame.game_id == 3) & (frame.ply_number == 4)].iloc[0]
    assert following.prev_1_available == 1 and following.prev_1_ply_from_fen_feature == 1
    forbidden = {ELIGIBLE, SOURCE_SPLIT, "MoveUCI", "FEN", "raw_cpl", "played_score_value"}
    assert forbidden.isdisjoint(prepared.predictors)
    assert prepared.predictors.count("maia_omitted_mass") == 1
    roles = frame[["game_id", "source_game_id", SOURCE_SPLIT, SPLIT_COLUMN]].drop_duplicates()
    assert roles.game_id.is_unique
    assert roles[SPLIT_COLUMN].value_counts().to_dict() == {"train": 2, "calibration": 1, "test": 1}
    assert roles.loc[roles[SPLIT_COLUMN] == "test", "game_id"].tolist() == [1]
    assert roles.loc[roles[SPLIT_COLUMN] == "calibration", SOURCE_SPLIT].tolist() == ["train"]
    unassigned = roles.drop(columns=SPLIT_COLUMN).iloc[::-1]
    repeat = assign_splits(unassigned, scored)
    expected = roles.set_index("game_id")[SPLIT_COLUMN].to_dict()
    assert repeat.set_index("game_id")[SPLIT_COLUMN].to_dict() == expected
    forged = roles[["game_id", SPLIT_COLUMN]].copy()
    forged[SPLIT_COLUMN] = forged[SPLIT_COLUMN].replace(
        {"test": "calibration", "calibration": "test"}
    )
    forged.to_csv(tmp_path / "forged.csv", index=False)
    with pytest.raises(TrainingContractError):
        assign_splits(unassigned, scored, tmp_path / "forged.csv")


@pytest.mark.parametrize("column,value", [
    ("pre_fen", chess.STARTING_FEN),
    ("preassigned_data_split", "train"),
    ("ply_number", "99"),
    ("sf_limit_value", "19"),
])
def test_scored_export_rejects_inconsistent_input(scored, column, value):
    frame = pd.read_csv(scored.paths.data_csv, dtype=str, keep_default_na=False)
    frame.loc[1, column] = value
    frame.to_csv(scored.paths.data_csv, index=False)
    with pytest.raises(DatasetValidationError):
        load_scored(scored, games=4, random_sample=False, progress=None)


def test_training_reuses_checkpoint_and_population_for_each_selection(scored, tmp_path):
    checkpoint = create_checkpoint(scored)
    groups = json.loads((checkpoint / MANIFEST_NAME).read_text())
    split_file = tmp_path / "split.csv"
    expected_keys = None
    for selected in (["fen"], ["maia"], ["maia_stockfish"], ["eval"], ["ratings", "maia", "maia_stockfish"]):
        switches = TrainingFeatures(
            use_fen="fen" in selected, use_clock=False, use_stockfish="eval" in selected,
            use_ratings="ratings" in selected, use_maia="maia" in selected,
            use_maia_stockfish="maia_stockfish" in selected,
        )
        prepared = prepare_training(
            checkpoint, replace(scored, training_features=switches),
            split_file if split_file.exists() else None, require_classes=False,
        )
        columns = [name for key in selected for name in groups[key]]
        if switches.use_maia or switches.use_maia_stockfish:
            columns.append("maia_omitted_mass")
        assert prepared.predictors == columns
        keys = prepared.frame[["game_id", "ply_number", SPLIT_COLUMN]]
        assert len(keys) == 11
        if expected_keys is None:
            expected_keys = keys
            keys[["game_id", SPLIT_COLUMN]].drop_duplicates().to_csv(split_file, index=False)
        pd.testing.assert_frame_equal(keys, expected_keys)
    with pytest.raises(TrainingContractError, match="extension"):
        prepare_training(checkpoint, scored, require_classes=False, feature_extension=tmp_path)


def test_scored_manifest_and_band_definitions_are_checked(scored):
    checkpoint = create_checkpoint(scored)
    bands = scored.targets.bands
    changed = (replace(bands[0], maximum=.4), replace(bands[1], minimum=.4), *bands[2:])
    with pytest.raises(CheckpointCompatibilityError, match="extraction configuration"):
        load_checkpoint(checkpoint, replace(scored, targets=replace(scored.targets, bands=changed)))
    path = checkpoint / MANIFEST_NAME
    groups = json.loads(path.read_text())
    groups["maia"].reverse()
    path.write_text(json.dumps(groups))
    with pytest.raises(CheckpointCompatibilityError, match="feature groups"):
        load_checkpoint(checkpoint, scored)


def test_default_checkpoint_reusable_for_board_only_and_all_features(scored):
    default = load_config()
    # Keep the default extraction and training settings on four synthetic games.
    config = replace(default, paths=scored.paths, split=scored.split,
                     sample_games=scored.sample_games, runtime=scored.runtime)
    checkpoint = create_checkpoint(config)
    manifest = json.loads((checkpoint / MANIFEST_NAME).read_text())
    baseline = prepare_training(checkpoint, config, require_classes=False)
    assert baseline.predictors == manifest["fen"]
    assert len(baseline.predictors) == 318
    smoke = load_config("configs/maia_stockfish_smoke.toml")
    combined = prepare_training(checkpoint, replace(config, training_features=smoke.training_features),
                                require_classes=False)
    assert len(combined.predictors) == 363
    keys = ["game_id", "ply_number", SPLIT_COLUMN]
    pd.testing.assert_frame_equal(baseline.frame[keys], combined.frame[keys])


def test_scored_config_presets_and_invalid_combinations():
    full = load_config()
    small = load_config("configs/maia_stockfish_smoke.toml")
    assert full.features == small.features
    assert full.sample_games == 30000 and full.split.test_games == 5000
    assert small.sample_games == 31 and small.split.test_games == 5
    for invalid in (
        replace(full, source_format="moves"), replace(full, sample_games=20000),
        replace(full, training_row_selector_column="MoveUCI"),
        replace(full, features=replace(full.features, eval_top_j=6)),
    ):
        with pytest.raises(ConfigError):
            validate_config(invalid)

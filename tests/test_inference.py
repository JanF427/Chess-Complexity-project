import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from chess_complexity.inference import scoring
from chess_complexity.modeling.training import TrainingContractError


def test_fen_row_rejects_invalid_and_terminal_positions():
    metadata = {"extraction": {"use_fen": True, "fen_feature_groups": [], "use_clock": False, "use_eval_stats": False}}
    with pytest.raises(TrainingContractError, match="Invalid FEN"):
        scoring._fen_feature_row("not-a-fen", metadata, [], clock_seconds=None, time_control=None)
    with pytest.raises(TrainingContractError, match="terminal"):
        scoring._fen_feature_row("7k/5Q2/7K/8/8/8/8/8 b - - 0 1", metadata, [], clock_seconds=None, time_control=None)


def test_fen_row_requires_clock_for_clock_models():
    metadata = {"extraction": {"use_fen": False, "fen_feature_groups": [], "use_clock": True, "use_eval_stats": False}}
    with pytest.raises(TrainingContractError, match="clock-seconds"):
        scoring._fen_feature_row("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", metadata, [], clock_seconds=None, time_control=None)


def test_checkpoint_search_ranks_ties_deterministically_and_keeps_duplicates():
    with TemporaryDirectory() as temp:
        root = Path(temp)
        model = root / "model"
        checkpoint = root / "checkpoint"
        model.mkdir()
        checkpoint.mkdir()
        pd.DataFrame({"game_id": [2, 1], "preassigned_data_split": ["test", "test"]}).to_csv(model / "split_game_ids.csv", index=False)
        (model / "training_config.json").write_text(json.dumps({
            "runtime": {"worker_threads": 1}, "evaluation_partition": "inner_validation",
            "target": {"bands": [
                {"name": "accurate", "decision_threshold": .4}, {"name": "inaccuracy", "decision_threshold": .3},
                {"name": "mistake", "decision_threshold": .15}, {"name": "blunder", "decision_threshold": .1},
                {"name": "severe_blunder", "decision_threshold": .05},
            ]},
        }))
        frame = pd.DataFrame({"game_id": [2, 1, 1], "ply_number": [4, 6, 7], "pre_fen": ["a", "a", "b"], "feature": [1., 2., 3.]})
        frame.to_pickle(checkpoint / "features.pkl")
        models = (object(), object(), object(), ["feature"], ["accurate", "inaccuracy", "mistake", "blunder", "severe_blunder"])
        probabilities = np.array([[.1, .6, .1, .1, .1], [.1, .6, .1, .1, .1], [.1, .2, .1, .5, .1]])
        with patch.object(scoring, "resolve_checkpoint", return_value=(checkpoint, {"checkpoint_file": "features.pkl", "checkpoint_sha256": "id"})), \
             patch.object(scoring, "_feature_columns", return_value=["feature"]), \
             patch.object(scoring, "load_model_run", return_value=models), \
             patch.object(scoring, "_score_loaded", return_value=(np.zeros(3), probabilities)):
            output, summary = scoring.search_checkpoint(model, checkpoint, split="test", top_n=3, max_games=2, output_root=root / "out")
        overall = pd.read_csv(output / "top_high_risk_fens.csv")
        assert overall["game_id"].tolist() == [1, 2, 1]
        assert len(overall) == 3
        assert summary["evaluation_partition"] == "inner_validation"

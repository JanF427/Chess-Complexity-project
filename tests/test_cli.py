import unittest
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from chess_complexity.cli import main
from chess_complexity.config import load_config
from chess_complexity.run_jobs import workspace_lock_path


class CliTests(unittest.TestCase):
    def test_workflow_status_succeeds(self):
        output = StringIO()
        with redirect_stdout(output):
            exit_code = main(["workflow-status"])
        self.assertEqual(exit_code, 0)
        self.assertIn("validate-config", output.getvalue())
        self.assertIn("extract-features", output.getvalue())

    def test_default_config_is_valid(self):
        output = StringIO()
        with redirect_stdout(output):
            exit_code = main(["validate-config"])
        self.assertEqual(exit_code, 0)
        self.assertIn("Configuration valid", output.getvalue())

    def test_training_requires_a_checkpoint(self):
        errors = StringIO()
        with redirect_stderr(errors), self.assertRaises(SystemExit) as raised:
            main(["train"])
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("--checkpoint", errors.getvalue())

    def test_automl_rejects_maia_feature_extension(self):
        errors = StringIO()
        with patch("chess_complexity.cli.tune_lightgbm") as tune, redirect_stderr(errors):
            exit_code = main([
                "train", "--checkpoint", "checkpoint", "--feature-extension", "maia",
                "--automl", "flaml", "--time-budget-minutes", "1",
                "--outer-split-game-ids", "outer", "--inner-split-game-ids", "inner",
            ])
        self.assertEqual(exit_code, 2)
        self.assertIn("--feature-extension", errors.getvalue())
        tune.assert_not_called()

    def test_direct_maia_commands_use_workspace_lock_with_custom_logs(self):
        config = load_config()
        root = config.paths.project_root
        config = replace(config, paths=replace(config.paths, logs_dir=root / "tmp" / "other-logs"))
        workflows = (
            (
                "benchmark-maia",
                ["--checkpoint", "checkpoint", "--feature-extension", "maia", "--output", "report",
                 "--time-budget-minutes", "1"],
                "chess_complexity.maia.experiment.supervised",
            ),
            (
                "extract-maia-stockfish-features",
                ["--checkpoint", "checkpoint", "--maia-extension", "maia", "--feature-extension",
                 "extension", "--engine", "stockfish", "--time-budget-minutes", "1"],
                "chess_complexity.maia.stockfish.extract",
            ),
        )
        for command, args, handler in workflows:
            with (
                self.subTest(command=command),
                patch("chess_complexity.cli.load_config", return_value=config),
                patch("chess_complexity.cli.run_lock", return_value=nullcontext()) as lock,
                patch(handler, return_value=Path("result")),
                redirect_stdout(StringIO()),
            ):
                self.assertEqual(main([command, *args]), 0)
                lock.assert_called_once_with(workspace_lock_path(root))

    def test_explain_models_forwards_bounded_options(self):
        output = StringIO()
        with patch("chess_complexity.cli.explain_models", return_value=Path("report")) as explain, redirect_stdout(output):
            exit_code = main([
                "explain-models", "--model-runs", "cfo", "random", "--checkpoint", "checkpoint",
                "--sample-size", "10", "--sample-seed", "46", "--time-budget-minutes", "2",
                "--worker-threads", "1",
            ])
        self.assertEqual(exit_code, 0)
        self.assertEqual(explain.call_args.args[0], (Path("cfo"), Path("random")))
        self.assertEqual(explain.call_args.kwargs["sample_size"], 10)

    def test_predict_fen_forwards_saved_model_contract(self):
        result = {"model_run": "model", "checkpoint": "checkpoint", "predicted_log_cpl": 0.1,
                  "bands": [], "elapsed_ms": 1.0, "warning": "warning"}
        with patch("chess_complexity.cli.predict_fen", return_value=result) as predict:
            exit_code = main(["predict-fen", "--model-run", "model", "--fen", "fen", "--format", "json"])
        self.assertEqual(exit_code, 0)
        self.assertEqual(predict.call_args.args, (Path("model"), "fen"))


if __name__ == "__main__":
    unittest.main()

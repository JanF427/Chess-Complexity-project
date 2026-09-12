import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from chess_complexity.cli import main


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

import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO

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


if __name__ == "__main__":
    unittest.main()

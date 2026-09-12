import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from chess_complexity.logging_utils import configure_logging


class LoggingTests(unittest.TestCase):
    def test_logger_writes_timestamped_file(self):
        with TemporaryDirectory() as temp_dir:
            logger, log_path = configure_logging("test", Path(temp_dir))
            logger.info("scaffold check")
            for handler in logger.handlers:
                handler.flush()

            self.assertTrue(log_path.is_file())
            self.assertIn("scaffold check", log_path.read_text(encoding="utf-8"))
            for handler in logger.handlers[:]:
                handler.close()
                logger.removeHandler(handler)


if __name__ == "__main__":
    unittest.main()

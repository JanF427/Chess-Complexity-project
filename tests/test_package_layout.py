import importlib
import unittest


class PackageLayoutTests(unittest.TestCase):
    def test_reserved_active_packages_are_importable(self):
        for module_name in (
            "chess_complexity.data",
            "chess_complexity.features",
            "chess_complexity.modeling",
            "chess_complexity.inference",
            "chess_complexity.reporting",
        ):
            with self.subTest(module_name=module_name):
                self.assertIsNotNone(importlib.import_module(module_name))


if __name__ == "__main__":
    unittest.main()

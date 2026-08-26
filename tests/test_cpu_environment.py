"""Smoke tests for the optional CPU model environment."""

from __future__ import annotations

import importlib
import unittest


class CpuEnvironmentTests(unittest.TestCase):
    def test_required_cpu_libraries_import(self):
        expected_symbols = {
            "catboost": "CatBoostClassifier",
            "flaml": "AutoML",
            "lightgbm": "LGBMClassifier",
            "shap": "TreeExplainer",
            "sklearn": "__version__",
            "xgboost": "XGBClassifier",
        }

        for module_name, symbol_name in expected_symbols.items():
            with self.subTest(module=module_name):
                module = importlib.import_module(module_name)
                self.assertTrue(
                    hasattr(module, symbol_name),
                    f"{module_name} does not expose {symbol_name}",
                )


if __name__ == "__main__":
    unittest.main()

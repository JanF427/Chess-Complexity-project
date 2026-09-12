import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator

from chess_complexity.config import load_config
from chess_complexity.modeling.training import MODEL_FAMILIES, build_estimators
from chess_complexity.paths import find_project_root


class BaselineRegistryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        root = find_project_root(Path(__file__))
        base = load_config(project_root=root)
        cls.config = replace(base, runtime=replace(base.runtime, worker_threads=1))
        cls.X = pd.DataFrame({"a": np.arange(30, dtype=float), "b": np.arange(30, dtype=float) % 3})
        cls.y_regression = np.linspace(0.0, 1.0, 30)
        cls.y_classification = np.repeat(np.arange(5), 6)

    def test_every_family_fits_and_returns_finite_probabilities(self):
        for family in MODEL_FAMILIES:
            with self.subTest(family=family):
                regression, classifier, _ = build_estimators(family, self.config)
                regression.fit(self.X, self.y_regression)
                classifier.fit(self.X, self.y_classification)
                probabilities = classifier.predict_proba(self.X.iloc[:2])
                self.assertTrue(np.isfinite(regression.predict(self.X.iloc[:2])).all())
                self.assertTrue(np.isfinite(probabilities).all())
                self.assertTrue(np.allclose(probabilities.sum(axis=1), 1.0))
                calibrated = CalibratedClassifierCV(FrozenEstimator(classifier), method="sigmoid")
                calibrated.fit(self.X, self.y_classification)
                self.assertTrue(np.allclose(calibrated.predict_proba(self.X.iloc[:2]).sum(axis=1), 1.0))

    def test_unknown_family_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            build_estimators("unknown", self.config)

    def test_imputed_families_accept_an_all_missing_feature(self):
        values = self.X.assign(all_missing=np.nan)
        for family in ("linear", "extra-trees", "random-forest"):
            with self.subTest(family=family):
                regressor, classifier, _ = build_estimators(family, self.config)
                regressor.fit(values, self.y_regression)
                classifier.fit(values, self.y_classification)
                self.assertTrue(np.isfinite(classifier.predict_proba(values.iloc[:1])).all())

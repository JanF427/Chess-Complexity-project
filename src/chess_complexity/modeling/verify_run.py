"""Fresh-interpreter verification of a saved run's feature-row predictions."""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from chess_complexity.modeling.training import (
    _check_predictions,
    _numeric_features,
    _peak_memory_bytes,
    load_model_run,
)


def main() -> None:
    directory = Path(sys.argv[1])
    regressor, _, calibrated, columns, classes = load_model_run(directory)
    features = joblib.load(directory / "reload_features.joblib")
    if features.columns.tolist() != columns:
        raise ValueError("Reload verification feature order differs from the saved model.")
    expected = json.loads((directory / "reload_expected.json").read_text(encoding="utf-8"))
    metadata = json.loads((directory / "training_config.json").read_text(encoding="utf-8"))
    with threadpool_limits(limits=metadata["runtime"]["worker_threads"]):
        values = _numeric_features(features)
        regression, probabilities = regressor.predict(values), calibrated.predict_proba(values)
    _check_predictions(regression, probabilities, len(features), len(classes))
    np.testing.assert_allclose(regression, expected["regression"], rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(probabilities, expected["probabilities"], rtol=1e-7, atol=1e-9)
    print(json.dumps({"status": "passed", "rows": len(features),
                      "peak_process_working_set_bytes": _peak_memory_bytes()}))


if __name__ == "__main__":
    main()

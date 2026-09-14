"""Saved Maia dependency and inference context validation."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from chess_complexity.checkpoints import sha256_file
from chess_complexity.features.clock import CLOCK_FEATURE_COLUMNS, inference_clock_feature_values
from chess_complexity.features.parsers import parse_time_control_components
from chess_complexity.maia.adapter import MaiaAdapter, upstream_pin
from chess_complexity.maia.extension import extraction_settings, join_extension, load_extension
from chess_complexity.maia.features import (
    EXTENSION_COLUMNS,
    Position,
    move_risks,
    summarize,
    validate_history,
)


def extension_contract(training, base_columns, model_columns):
    record = training.get("identities", {}).get("feature_extension")
    if record is None:
        return None
    if "settings" not in record or "dependency" not in record:
        # Compatibility for the first standalone training runs: authenticate
        # the small provenance files against the saved seal before using them.
        directory = Path(record["path"])
        if sha256_file(directory / "completion.json") != record["seal_sha256"]:
            raise ValueError("Saved Maia extension seal differs.")
        seal = json.loads((directory / "completion.json").read_text(encoding="utf-8"))
        if seal.get("status") != "complete":
            raise ValueError("Saved Maia extension is incomplete.")
        for name in ("identity.json", "dependency.json"):
            if sha256_file(directory / name) != seal["files"].get(name):
                raise ValueError("Saved Maia extension provenance is corrupt.")
        if sha256_file(directory / "identity.json") != record["identity_sha256"]:
            raise ValueError("Saved Maia extension identity differs.")
        identity = json.loads((directory / "identity.json").read_text(encoding="utf-8"))
        record = {**record, "settings": identity["settings"],
                  "dependency": json.loads((directory / "dependency.json").read_text(encoding="utf-8"))}
    if (record["columns"] != EXTENSION_COLUMNS or model_columns != base_columns + EXTENSION_COLUMNS
            or record["settings"] != extraction_settings()
            or record["dependency"]["upstream"] != upstream_pin()):
        raise ValueError("Saved Maia extension feature order or dependency differs.")
    return record


def feature_row(record, fen, *, mover_rating, opponent_rating, preceding_fens,
                allow_history_padding, clock_seconds, time_control, weights=None):
    history = tuple(preceding_fens or ())
    if len(history) < 7 and not allow_history_padding:
        raise ValueError("Missing Maia history: provide seven preceding FENs or --allow-history-padding.")
    if mover_rating is None or opponent_rating is None:
        raise ValueError("Maia-enabled models require mover and opponent ratings.")
    if clock_seconds is not None and (not np.isfinite(clock_seconds) or clock_seconds < 0):
        raise ValueError("Pre-move clock must be finite and nonnegative when supplied.")
    if time_control is not None:
        base, inc = parse_time_control_components(time_control)
        if not np.isfinite(base) or not np.isfinite(inc) or base <= 0 or inc < 0:
            raise ValueError("Invalid time control; expected a positive base and nonnegative increment.")
    position = Position(fen, history, float(mover_rating), float(opponent_rating))
    validate_history(position)
    dependency = record["dependency"]
    adapter = MaiaAdapter(weights or Path(dependency["weights_path"]),
                          threads=dependency["threads"], pin=dependency["upstream"])
    if adapter.provenance["torch_version"] != dependency["torch_version"]:
        raise ValueError("Installed PyTorch differs from saved Maia inference dependency.")
    policy = adapter.predict([position])[0]
    values = {**summarize(fen, policy, move_risks(fen)),
              "mover_rating": float(mover_rating), "opponent_rating": float(opponent_rating),
              "rating_difference": float(mover_rating) - float(opponent_rating),
              **inference_clock_feature_values(clock_seconds, time_control)}
    return (pd.DataFrame([[values[name] for name in EXTENSION_COLUMNS]], columns=EXTENSION_COLUMNS),
            {"preceding_positions_supplied": len(history), "padded_positions": 7 - len(history),
             "padding_used": len(history) < 7,
             "padding_method": "upstream repeats earliest available position",
             "missing_clock_features": [name for name in CLOCK_FEATURE_COLUMNS if pd.isna(values[name])],
             "mover_rating": mover_rating, "opponent_rating": opponent_rating,
             "dependency": dependency})


def cached_rows(record, frame, parent, override=None):
    directory = override or Path(record["path"])
    if sha256_file(directory / "completion.json") != record["seal_sha256"]:
        raise ValueError("Saved Maia extension seal differs.")
    return join_extension(frame, load_extension(directory, frame, parent, subset=True))

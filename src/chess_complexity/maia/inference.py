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
    MAIA_COLUMNS,
    RATING_COLUMNS,
    Position,
    move_risks,
    summarize,
    validate_history,
)


def extension_contract(training, base_columns, model_columns, *, selected_columns=None):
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
    columns = EXTENSION_COLUMNS if selected_columns is None else selected_columns
    if (record["columns"] != EXTENSION_COLUMNS or model_columns != base_columns + columns
            or record["settings"] != extraction_settings()
            or record["dependency"]["upstream"] != upstream_pin()):
        raise ValueError("Saved Maia extension feature order or dependency differs.")
    return {**record, "selected_columns": columns}


def feature_row(record, fen, *, mover_rating, opponent_rating, preceding_fens,
                allow_history_padding, clock_seconds, time_control, weights=None):
    columns = record.get("selected_columns", EXTENSION_COLUMNS)
    use_maia = bool(set(columns).intersection(MAIA_COLUMNS))
    use_ratings = bool(set(columns).intersection(RATING_COLUMNS))
    values = {}
    context = None
    if use_maia or use_ratings:
        if any(r is None or not np.isfinite(r) or r < 0 for r in (mover_rating, opponent_rating)):
            raise ValueError("This model requires finite nonnegative mover and opponent ratings.")
    if use_ratings:
        values.update(mover_rating=mover_rating, opponent_rating=opponent_rating,
                      rating_difference=mover_rating - opponent_rating)
    if set(columns).intersection(CLOCK_FEATURE_COLUMNS):
        if not use_maia and (clock_seconds is None or time_control is None):
            raise ValueError("Clock-enabled models require --clock-seconds and --time-control.")
        if clock_seconds is not None and (not np.isfinite(clock_seconds) or clock_seconds < 0):
            raise ValueError("Pre-move clock must be finite and nonnegative when supplied.")
        if time_control is not None:
            base, inc = parse_time_control_components(time_control)
            if not np.isfinite(base) or not np.isfinite(inc) or base <= 0 or inc < 0:
                raise ValueError("Invalid time control; expected a positive base and nonnegative increment.")
        values.update(inference_clock_feature_values(clock_seconds, time_control))
    if use_maia:
        history = tuple(preceding_fens or ())
        if len(history) < 7 and not allow_history_padding:
            raise ValueError("Missing Maia history: provide seven preceding FENs or --allow-history-padding.")
        position = Position(fen, history, float(mover_rating), float(opponent_rating))
        validate_history(position)
        dependency = record["dependency"]
        adapter = MaiaAdapter(weights or Path(dependency["weights_path"]),
                              threads=dependency["threads"], pin=dependency["upstream"])
        if adapter.provenance["torch_version"] != dependency["torch_version"]:
            raise ValueError("Installed PyTorch differs from saved Maia inference dependency.")
        policy = adapter.predict([position])[0]
        values.update(summarize(fen, policy, move_risks(fen)))
        context = {
            "preceding_positions_supplied": len(history), "padded_positions": 7 - len(history),
            "padding_used": len(history) < 7,
            "padding_method": "upstream repeats earliest available position",
            "missing_clock_features": [name for name in CLOCK_FEATURE_COLUMNS
                                       if name in columns and pd.isna(values[name])],
            "mover_rating": mover_rating, "opponent_rating": opponent_rating,
            "dependency": dependency,
        }
    return pd.DataFrame([[values[name] for name in columns]], columns=columns), context


def cached_rows(record, frame, parent, override=None):
    directory = override or Path(record["path"])
    if sha256_file(directory / "completion.json") != record["seal_sha256"]:
        raise ValueError("Saved Maia extension seal differs.")
    return join_extension(frame, load_extension(directory, frame, parent, subset=True))

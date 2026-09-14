## Clock-derived features.
## ========================
## Reconstruct each player's pre-move clock and low-time flags from the raw post-move Clock column plus the game's TimeControl.
## Mirrors fen_features and eval_features: a single entry point that adds columns to the DataFrame.

import numpy as np
import pandas as pd

from chess_complexity.features.parsers import parse_clock_seconds, parse_time_control_components

CLOCK_FEATURE_COLUMNS = (
    "time_control_base_seconds",
    "time_control_increment_seconds",
    "own_pre_move_clock_seconds",
    "own_pre_move_clock_fraction",
    "own_low_time_30s",
    "own_low_time_10s",
)


## Derive the per-row clock columns once `own_pre_move_clock_seconds` and `time_control_base_seconds` have been populated.
## Shared between bulk training (where the pre-move clock comes from groupby + shift) and single-FEN inference (where it comes from the caller).
def _derive_clock_output_columns(df: pd.DataFrame) -> pd.DataFrame:
    base = df["time_control_base_seconds"].replace(0, np.nan)
    df["own_pre_move_clock_fraction"] = df["own_pre_move_clock_seconds"] / base
    df["own_low_time_30s"] = (df["own_pre_move_clock_seconds"] <= 30).astype(float)
    df["own_low_time_10s"] = (df["own_pre_move_clock_seconds"] <= 10).astype(float)
    missing_pre_move_clock = df["own_pre_move_clock_seconds"].isna()
    df.loc[missing_pre_move_clock, ["own_low_time_30s", "own_low_time_10s"]] = np.nan
    return df


## Append pre-move clock, time-fraction, and low-time flags.
## Input columns required: Clock, TimeControl, GameNum, Player.
## Output adds: own_pre_move_clock_seconds, own_pre_move_clock_fraction, own_low_time_30s, own_low_time_10s (plus internal helper columns prefixed with "_" or "time_control_*" used by other steps / dropped by the preprocessor).
def add_clock_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["_post_move_clock_seconds"] = df["Clock"].apply(parse_clock_seconds)

    time_controls = df["TimeControl"].apply(parse_time_control_components)
    df["time_control_base_seconds"] = [item[0] for item in time_controls]
    df["time_control_increment_seconds"] = [item[1] for item in time_controls]

    if "PreMoveClockSeconds" in df:
        df["_prev_own_clock_seconds"] = pd.to_numeric(df["PreMoveClockSeconds"], errors="coerce")
    else:
        df["_prev_own_clock_seconds"] = df.groupby(["GameNum", "Player"])[
            "_post_move_clock_seconds"
        ].shift(1)
    # Lichess post-move clocks already include the increment for the next turn.
    df["own_pre_move_clock_seconds"] = df["_prev_own_clock_seconds"]

    return _derive_clock_output_columns(df)


## Build the clock-feature column dict for a single position at inference time, given the side-to-move's pre-move clock (in seconds) and the TimeControl string.
## Mirrors the column shape produced by `add_clock_features` so the inference path doesn't drift from training.
def inference_clock_feature_values(pre_move_clock_seconds, time_control: str) -> dict:
    base_seconds, increment_seconds = parse_time_control_components(time_control)
    clock = np.nan if pre_move_clock_seconds is None else float(pre_move_clock_seconds)
    base = np.nan if pd.isna(base_seconds) else float(base_seconds)

    if pd.isna(clock) or pd.isna(base) or base == 0:
        clock_fraction = np.nan
    else:
        clock_fraction = clock / base

    return {
        "_post_move_clock_seconds": np.nan,
        "time_control_base_seconds": base_seconds,
        "time_control_increment_seconds": increment_seconds,
        "_prev_own_clock_seconds": np.nan,
        "own_pre_move_clock_seconds": clock,
        "own_pre_move_clock_fraction": clock_fraction,
        "own_low_time_30s": np.nan if pd.isna(clock) else float(clock <= 30),
        "own_low_time_10s": np.nan if pd.isna(clock) else float(clock <= 10),
    }

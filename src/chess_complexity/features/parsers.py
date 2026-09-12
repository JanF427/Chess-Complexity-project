## String parsers for clock and engine-evaluation fields.
## ======================================================
## Pure value parsers extracted from the main pipeline.
##  They take a single raw cell value and return a numeric (or NaN/None) so the rest of the pipeline can stay declarative.

import re

import numpy as np

_CLOCK_RE = re.compile(r"^\s*(\d+):(\d+):(\d+)\s*$")


## Parse an H:MM:SS clock string into total seconds.
def parse_clock_seconds(value) -> float:
    if not isinstance(value, str):
        return np.nan
    m = _CLOCK_RE.match(value)
    if not m:
        return np.nan
    h, mm, ss = (int(g) for g in m.groups())
    return float(h * 3600 + mm * 60 + ss)


## Parse a TimeControl string like "180+2" into (base_seconds, increment_seconds).
## Returns (nan, nan) for missing, blank, or unparseable values.
## A bare "180" (no "+") is treated as base only with zero increment.
def parse_time_control_components(time_control) -> tuple:
    if not isinstance(time_control, str):
        return np.nan, np.nan

    text = time_control.strip()
    if not text or text in {"-", "?"}:
        return np.nan, np.nan

    if "+" in text:
        base_text, increment_text = text.split("+", 1)
    else:
        base_text, increment_text = text, "0"

    try:
        return float(base_text), float(increment_text)
    except ValueError:
        return np.nan, np.nan


## Parse an eval string into pawns (white perspective), handling mate notation.
## `mate_pawns` is the magnitude returned for "#N"/"#-N" entries; the sign follows the mate's sign so it stays interpretable from white's perspective.
def parse_eval_pawns(value, mate_pawns: float):
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value) if np.isfinite(value) else None
    if not isinstance(value, str):
        return None
    s = value.strip()
    if not s:
        return None
    if s.startswith("#"):
        try:
            mate_value = int(s[1:])
        except ValueError:
            return None
        return mate_pawns if mate_value > 0 else -mate_pawns
    try:
        parsed = float(s)
        return parsed if np.isfinite(parsed) else None
    except ValueError:
        return None

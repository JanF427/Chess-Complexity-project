## Eval-statistic features.
## ========================
## Per-row features derived from the engine's per-move evaluations (Eval_Var1..N and the optional Eval_Depth* columns) in `data.csv`.
## Mirrors fen_features.py: one `extract_eval_features(row, ...)` entry point gated by a feature-toggle dict.
## Thresholds (mate magnitude, top-N for gap stats, forced-line gap) are passed in so this module owns no pipeline config.

import numpy as np
import pandas as pd

from chess_complexity.features.parsers import parse_eval_pawns


def eval_feature_columns(config: dict, top_j: int) -> list[str]:
    columns = []
    if config.get("best_eval"):
        columns.append("best_eval")
    if config.get("eval_mean"):
        columns.append("eval_mean")
    if config.get("best_second_gap"):
        columns.append("best_second_eval_gap")
    if config.get("avg_top_j_gap"):
        columns.append(f"avg_top_{top_j}_eval_gap")
    if config.get("eval_range"):
        columns.append("top_eval_range")
    if config.get("mate_distance"):
        columns.extend(
            [
                "moves_to_mate",
                "signed_mate_for_mover",
                "mate_for_mover",
                "mate_against_mover",
            ]
        )
    if config.get("forced_line"):
        columns.extend(
            [
                "forced_line_playable_moves",
                "forced_line_best_gap",
                "is_forced_line",
            ]
        )
    if config.get("max_depth_eval_swing"):
        columns.extend(["max_depth_eval_swing", "depth_eval_range"])
    return columns


def _parse_mate_value(value):
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text.startswith("#"):
        return None
    try:
        return int(text[1:])
    except ValueError:
        return None


## Collect Eval_Var* columns present in the DataFrame.
def _eval_columns(df: pd.DataFrame):
    prefix = "Eval_Var"
    cols = sorted((c for c in df.columns if c.startswith(prefix) and c[len(prefix):].isdigit()),
                  key=lambda c: int(c[len(prefix):]))
    if cols != [f"Eval_Var{i}" for i in range(1, len(cols) + 1)]:
        raise ValueError("Eval_Var columns must be consecutively numbered from 1.")
    return cols


## Collect optional per-depth eval columns produced by the Stockfish script.
def _eval_depth_columns(df: pd.DataFrame):
    prefix = "Eval_Depth"
    cols = [c for c in df.columns if c.startswith(prefix) and c[len(prefix) :].isdigit()]
    return sorted(cols, key=lambda c: int(c[len(prefix) :]))


## Compute eval-stat features from Eval_Var1..N for one row.
def extract_eval_features(
    row: pd.Series,
    eval_cols,
    depth_cols,
    config: dict,
    mate_pawns: float,
    top_j: int,
    forced_line_gap_pawns: float,
) -> dict:
    side_white = row.get("Player") == "w"

    parsed = []
    for col in eval_cols:
        v = parse_eval_pawns(row.get(col), mate_pawns)
        if v is None:
            # Only a contiguous prefix has known candidate ranks. Missing tails
            # occur normally when fewer legal moves than MultiPV are available.
            break
        parsed.append(v)

    out = {}
    own_evals = [v if side_white else -v for v in parsed]

    if config.get("best_eval"):
        out["best_eval"] = own_evals[0] if own_evals else np.nan
    if config.get("eval_mean"):
        out["eval_mean"] = float(np.mean(own_evals)) if own_evals else np.nan
    if config.get("best_second_gap"):
        out["best_second_eval_gap"] = own_evals[0] - own_evals[1] if len(own_evals) >= 2 else np.nan
    if config.get("avg_top_j_gap"):
        top_evals = own_evals[: min(top_j, len(own_evals))]
        col_name = f"avg_top_{top_j}_eval_gap"
        if len(top_evals) >= 2:
            out[col_name] = float(
                np.mean([top_evals[0] - candidate_eval for candidate_eval in top_evals[1:]])
            )
        else:
            out[col_name] = np.nan
    if config.get("eval_range"):
        out["top_eval_range"] = own_evals[0] - own_evals[-1] if len(own_evals) >= 2 else np.nan
    if config.get("mate_distance"):
        mate_value = _parse_mate_value(row.get(eval_cols[0])) if eval_cols else None
        if mate_value is None:
            out["moves_to_mate"] = np.nan
            out["signed_mate_for_mover"] = np.nan
            out["mate_for_mover"] = 0.0
            out["mate_against_mover"] = 0.0
        else:
            signed_mate = mate_value if side_white else -mate_value
            out["moves_to_mate"] = abs(mate_value)
            out["signed_mate_for_mover"] = signed_mate
            out["mate_for_mover"] = float(signed_mate > 0)
            out["mate_against_mover"] = float(signed_mate < 0)
    if config.get("forced_line"):
        if len(own_evals) >= 2:
            gaps = [own_evals[0] - candidate_eval for candidate_eval in own_evals[1:]]
            playable_moves = 1 + sum(gap <= forced_line_gap_pawns for gap in gaps)
            out["forced_line_playable_moves"] = playable_moves
            out["forced_line_best_gap"] = own_evals[0] - own_evals[1]
            out["is_forced_line"] = float(playable_moves <= 1)
        else:
            out["forced_line_playable_moves"] = np.nan
            out["forced_line_best_gap"] = np.nan
            out["is_forced_line"] = np.nan
    if config.get("max_depth_eval_swing"):
        depth_evals = []
        for col in depth_cols:
            v = parse_eval_pawns(row.get(col), mate_pawns)
            if v is not None:
                depth_evals.append(v if side_white else -v)
        if len(depth_evals) >= 2:
            swings = [abs(depth_evals[i] - depth_evals[i - 1]) for i in range(1, len(depth_evals))]
            out["max_depth_eval_swing"] = max(swings)
            out["depth_eval_range"] = max(depth_evals) - min(depth_evals)
        else:
            out["max_depth_eval_swing"] = np.nan
            out["depth_eval_range"] = np.nan

    return out

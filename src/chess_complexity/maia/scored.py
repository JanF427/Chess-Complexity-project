"""Pre-move features from retained Maia candidates and independently scored moves.

Scores in this export already use the mover's perspective. No observed move,
played score, post-move position or loss enters these calculations.
"""

from __future__ import annotations

import math

import chess

from chess_complexity.config import ProjectConfig
from chess_complexity.maia.features import MAIA_COLUMNS, move_risks

RETAINED_COLUMNS = [name.replace("maia_", "maia_retained_", 1) for name in MAIA_COLUMNS]
_MASS_TOLERANCE = 1e-6


def _eval_columns(top_j: int) -> list[str]:
    return [
        "best_eval", "eval_mean", "best_second_eval_gap", f"avg_top_{top_j}_eval_gap",
        "top_eval_range", "moves_to_mate", "signed_mate_for_mover", "mate_for_mover",
        "mate_against_mover", "forced_line_playable_moves", "forced_line_best_gap",
        "is_forced_line",
    ]


def feature_groups(config: ProjectConfig) -> dict[str, list[str]]:
    features = config.features
    combined = features.use_maia_stockfish
    return {
        "eval": _eval_columns(features.eval_top_j) if features.use_eval_stats else [],
        "maia": RETAINED_COLUMNS.copy() if features.use_maia else [],
        "maia_stockfish": [f"maia_sf_probability_{b.name}" for b in config.targets.bands]
        if combined else [],
        "omitted": ["maia_omitted_mass"] if features.use_maia or combined else [],
    }


def _score(row: dict, prefix: str, i: int, mate_cp: int) -> tuple[int, float | None]:
    """Keep the original mate distance separately, including signed mate zero."""
    kind = row[f"{prefix}_score_type_{i}"]
    raw = str(row[f"{prefix}_score_value_{i}"])
    value = int(raw)
    if kind == "cp":
        return value, None
    if kind != "mate" or (value == 0 and raw not in ("+0", "-0")):
        raise ValueError(f"Invalid candidate score {kind!r} {raw!r}.")
    return (-mate_cp if raw.startswith("-") else mate_cp), float(raw)


def _eval_stats(top: dict, config: ProjectConfig) -> list[float]:
    # Discovery rank can disagree with the fresh, equal-depth child searches.
    # Stable sorting retains discovery order for tied independent scores.
    ranked = sorted(top.values(), key=lambda score: -score[0])
    best, mate = ranked[0]
    gaps = [(best - score) / 100 for score, _ in ranked[1:]]
    limit = config.features.forced_line_gap_pawns
    playable = 1 + sum(gap <= limit for gap in gaps)
    top_gaps = gaps[:config.features.eval_top_j - 1]
    gap = gaps[0] if gaps else math.nan
    return [
        best / 100, sum(score for score, _ in ranked) / (100 * len(ranked)), gap,
        sum(top_gaps) / len(top_gaps) if top_gaps else math.nan,
        gaps[-1] if gaps else math.nan,
        abs(mate) if mate is not None else math.nan, mate if mate is not None else math.nan,
        float(mate is not None and best > 0), float(mate is not None and best < 0),
        float(playable) if gaps else math.nan, gap, float(playable == 1) if gaps else math.nan,
    ]


def _retained_policy(row: dict, legal: set[str]) -> tuple[dict[str, float], float]:
    count = int(row["maia_move_count"])
    if not 1 <= count <= len(legal) or row.get("maia_status", "ok") != "ok":
        raise ValueError("Invalid retained Maia count or status.")
    policy = {}
    for i in range(1, count + 1):
        move = row[f"maia_move_{i}"]
        probability = float(row[f"maia_probability_{i}"])
        if move not in legal or move in policy or not 0 <= probability <= 1:
            raise ValueError("Illegal or duplicate Maia move or invalid probability.")
        policy[move] = probability
    retained = float(row["maia_retained_mass"])
    omitted = float(row["maia_omitted_mass"])
    if (not 0 <= omitted <= 1 or not 0.95 - _MASS_TOLERANCE <= retained <= 1 + _MASS_TOLERANCE
            or abs(math.fsum(policy.values()) - retained) > _MASS_TOLERANCE
            or abs(retained + omitted - 1) > _MASS_TOLERANCE):
        raise ValueError("Inconsistent retained and omitted Maia probability mass.")
    return policy, omitted


def _retained_stats(fen: str, policy: dict[str, float]) -> list[float]:
    """Use raw retained contributions, never assign omitted mass to any move.

    Entropy is scaled by the log of the legal move count. Risk spread uses
    the retained first moment as its center. The minimum is over retained moves.
    """
    records = move_risks(fen)
    risks = {r["uci"]: r for r in records}
    ranked = sorted(policy, key=lambda move: (-policy[move], move))
    p = [policy[m] for m in ranked]
    rows = [risks[m] for m in ranked]
    mean = sum(prob * r["risk"] for prob, r in zip(p, rows))
    minimum = min(r["risk"] for r in rows)
    entropy = -sum(prob * math.log(prob) for prob in p if prob)
    flags = ("capture", "check", "quiet", "promotion", "castling")

    def mass(key):
        return sum(prob for prob, r in zip(p, rows) if r[key])

    return [
        p[0], sum(p[:3]), sum(p[:5]),
        p[0] - p[1] if len(p) > 1 else (p[0] if len(records) == 1 else math.nan),
        entropy, entropy / math.log(len(records)) if len(records) > 1 else 0.0,
        *(mass(key) for key in flags),
        mean, math.sqrt(sum(prob * (r["risk"] - mean) ** 2 for prob, r in zip(p, rows))),
        sum(prob for prob, r in zip(p, rows) if r["risk"] > 0),
        mass("positive_exchange"), mass("mate_in_one"), rows[0]["risk"],
        sum(prob for prob, r in zip(p, rows) if r["risk"] == minimum),
    ]


def extract_candidates(row: dict, config: ProjectConfig) -> dict[str, float]:
    """Extract enabled groups from a scored CSV row or an equivalent pre-move input."""
    groups = feature_groups(config)
    if not any(groups.values()):
        return {}
    board = chess.Board(row["pre_fen"])
    legal = {move.uci() for move in board.legal_moves}
    if not board.is_valid() or not legal:
        raise ValueError("Expected a valid pre-move position with legal moves.")
    result = {}
    top = {}
    mate_cp = round(100 * config.features.eval_mate_pawns)
    if groups["eval"] or groups["maia_stockfish"]:
        if row.get("stockfish_status", "ok") != "ok":
            raise ValueError("Stockfish scores unavailable.")
        for i in range(1, min(5, len(legal)) + 1):
            move = row[f"sf_top_move_{i}"]
            if move in top or move not in legal:
                raise ValueError("Illegal or duplicate Stockfish move.")
            top[move] = _score(row, "sf_top", i, mate_cp)
    if groups["eval"]:
        result.update(zip(groups["eval"], _eval_stats(top, config), strict=True))
    if groups["omitted"]:
        policy, omitted = _retained_policy(row, legal)
        if groups["maia"]:
            stats = _retained_stats(row["pre_fen"], policy)
            result.update(zip(groups["maia"], stats, strict=True))
        if groups["maia_stockfish"]:
            scores = top.copy()
            for i, move in enumerate(policy, 1):
                score = _score(row, "maia", i, mate_cp)
                if scores.setdefault(move, score) != score:
                    raise ValueError("Conflicting scores for the same candidate move.")
            best = max(score for score, _ in scores.values())
            masses = [0.0] * len(config.targets.bands)
            for move, probability in policy.items():
                # Integer subtraction preserves exact boundaries such as 30 cp.
                loss = (best - scores[move][0]) / 100
                for index, band in enumerate(config.targets.bands):
                    if ((band.minimum is None or loss >= band.minimum)
                            and (band.maximum is None or loss < band.maximum)):
                        masses[index] += probability
                        break
                else:
                    raise ValueError("Candidate loss falls outside the configured bands.")
            result.update(zip(groups["maia_stockfish"], masses, strict=True))
        result["maia_omitted_mass"] = omitted
    return result

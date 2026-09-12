"""Outcome-independent summaries of a complete human move distribution."""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import pairwise

import chess
import numpy as np

from chess_complexity.features.clock import CLOCK_FEATURE_COLUMNS
from chess_complexity.features.fen import _attacked_undefended_profile, _legal_exchange_gain

MAIA_COLUMNS = [f"maia_{name}" for name in (
    "top1_probability", "top3_mass", "top5_mass", "top1_top2_gap", "entropy",
    "normalized_entropy", "capture_mass", "check_mass", "quiet_mass", "promotion_mass",
    "castling_mass", "risk_mean", "risk_std", "unsafe_mass", "positive_exchange_mass",
    "mate_in_one_mass", "top1_risk", "minimum_risk_mass",
)]
RATING_COLUMNS = ["mover_rating", "opponent_rating", "rating_difference"]
EXTENSION_COLUMNS = MAIA_COLUMNS + RATING_COLUMNS + list(CLOCK_FEATURE_COLUMNS)
KEYS = ["game_id", "ply_number"]


@dataclass(frozen=True)
class Position:
    fen: str
    preceding_fens: tuple[str, ...]
    mover_rating: float
    opponent_rating: float

    def __post_init__(self):
        if len(self.preceding_fens) > 7:
            raise ValueError("Maia accepts at most seven preceding FENs.")
        for rating in (self.mover_rating, self.opponent_rating):
            if not math.isfinite(rating) or rating < 0:
                raise ValueError("Maia requires both finite, nonnegative ratings.")
        if not chess.Board(self.fen).is_valid():
            raise ValueError("Invalid current FEN.")


def validate_history(position: Position) -> None:
    """Require oldest-to-newest legal consecutive positions, ending before current."""
    boards = [chess.Board(fen) for fen in (*position.preceding_fens, position.fen)]
    for before, after in pairwise(boards):
        if not before.is_valid() or not after.is_valid():
            raise ValueError("Invalid history FEN.")
        for move in before.legal_moves:
            child = before.copy(stack=False)
            child.push(move)
            if child.fen() == after.fen():
                break
        else:
            raise ValueError("History contains a gap, future position, or illegal transition.")


def move_risks(fen: str) -> list[dict]:
    board = chess.Board(fen)
    records = []
    for move in sorted(board.legal_moves, key=lambda m: m.uci()):
        capture, check = board.is_capture(move), board.gives_check(move)
        after = board.copy(stack=False)
        after.push(move)
        best, mate = 0.0, False
        for reply in after.legal_moves:
            if after.is_capture(reply):
                best = max(best, float(_legal_exchange_gain(after, reply)))
            if after.gives_check(reply):
                child = after.copy(stack=False)
                child.push(reply)
                mate |= child.is_checkmate()
        hanging = float(_attacked_undefended_profile(after, not board.turn)["value"])
        records.append({
            "uci": move.uci(), "risk": 100.0 if mate else max(0.0, best, hanging),
            "positive_exchange": best > 0, "mate_in_one": mate,
            "capture": capture, "check": check, "quiet": not capture and not check,
            "promotion": move.promotion is not None, "castling": board.is_castling(move),
        })
    if not records:
        raise ValueError("Cannot construct Maia features for a position without legal moves.")
    return records


def summarize(fen: str, policy: dict[str, float], records: list[dict]) -> dict[str, float]:
    legal = sorted(move.uci() for move in chess.Board(fen).legal_moves)
    if not legal or sorted(policy) != legal or [r["uci"] for r in records] != legal:
        raise ValueError("Policy/risk cache must cover every legal move exactly in UCI order.")
    p = np.asarray([policy[m] for m in legal], dtype=float)
    if not np.isfinite(p).all() or (p < 0).any() or not np.isclose(p.sum(), 1, atol=1e-6):
        raise ValueError("Invalid normalized legal-move distribution.")
    p = p / p.sum()
    risk = np.asarray([r["risk"] for r in records], dtype=float)
    if not np.isfinite(risk).all() or (risk < 0).any():
        raise ValueError("Invalid tactical risk cache.")
    ranked = sorted(range(len(p)), key=lambda i: (-p[i], legal[i]))
    entropy = float(-np.sum(p[p > 0] * np.log(p[p > 0])))
    mean = float(p @ risk)
    values = [p[ranked[0]], p[ranked[:3]].sum(), p[ranked[:5]].sum(),
              p[ranked[0]] - (p[ranked[1]] if len(p) > 1 else 0), entropy,
              entropy / math.log(len(p)) if len(p) > 1 else 0]
    values += [sum(p[i] for i, r in enumerate(records) if r[name])
               for name in ("capture", "check", "quiet", "promotion", "castling")]
    values += [mean, float(np.sqrt(p @ ((risk - mean) ** 2))), p[risk > 0].sum(),
               sum(p[i] for i, r in enumerate(records) if r["positive_exchange"]),
               sum(p[i] for i, r in enumerate(records) if r["mate_in_one"]),
               risk[ranked[0]], p[risk == risk.min()].sum()]
    return dict(zip(MAIA_COLUMNS, map(float, values), strict=True))

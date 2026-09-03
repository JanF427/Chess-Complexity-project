"""Chunked source loading and verified pre-move reconstruction."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import chess
import numpy as np
import pandas as pd

REQUIRED_COLUMNS = (
    "GameNum", "GameID", "TimeControl", "WhiteElo", "BlackElo", "MoveNumber",
    "Player", "MoveUCI", "FEN", "CPL",
)


class DatasetValidationError(ValueError):
    """Raised when source rows cannot safely form pre-move positions."""


@dataclass(frozen=True)
class SampleSummary:
    games: int
    rows: int
    dropped_first_rows: int


def validate_header(path: Path) -> list[str]:
    columns = pd.read_csv(path, nrows=0).columns.tolist()
    missing = sorted(set(REQUIRED_COLUMNS) - set(columns))
    if missing:
        raise DatasetValidationError(f"Source CSV is missing required columns: {', '.join(missing)}")
    return columns


def _chunks(path: Path, chunk_rows: int, usecols: list[str] | None = None) -> Iterable[pd.DataFrame]:
    return pd.read_csv(path, usecols=usecols, chunksize=chunk_rows)


def load_game_sample(
    path: Path,
    *,
    games: int,
    random_sample: bool,
    seed: int,
    chunk_rows: int,
) -> pd.DataFrame:
    """Load complete games from a CSV without materialising the whole source."""

    validate_header(path)
    if random_sample:
        ids: set[int] = set()
        for chunk in _chunks(path, chunk_rows, ["GameNum"]):
            ids.update(pd.to_numeric(chunk["GameNum"], errors="raise").astype(int).tolist())
        if games > len(ids):
            raise DatasetValidationError(f"Requested {games} games but source contains {len(ids)}.")
        selected = set(np.random.default_rng(seed).choice(sorted(ids), size=games, replace=False).tolist())
        kept = [chunk.loc[chunk["GameNum"].isin(selected)].copy() for chunk in _chunks(path, chunk_rows)]
    else:
        selected: set[int] = set()
        kept: list[pd.DataFrame] = []
        for chunk in _chunks(path, chunk_rows):
            values = pd.to_numeric(chunk["GameNum"], errors="raise").astype(int)
            for game_id in values.drop_duplicates():
                if len(selected) < games:
                    selected.add(int(game_id))
            kept.append(chunk.loc[values.isin(selected)].copy())
            # The source is ordered by GameNum. Once a later game begins, all selected games ended.
            if len(selected) == games and int(values.min()) > max(selected):
                break
        if len(selected) < games:
            raise DatasetValidationError(f"Requested {games} games but source ended after {len(selected)}.")
    data = pd.concat(kept, ignore_index=True)
    found = set(pd.to_numeric(data["GameNum"], errors="raise").astype(int).unique())
    if found != selected:
        raise DatasetValidationError("Sampling did not retain complete selected games.")
    return data


def reconstruct_pre_move_positions(data: pd.DataFrame) -> tuple[pd.DataFrame, SampleSummary]:
    """Validate game rows and attach a verified pre-move FEN to usable plies."""

    missing = sorted(set(REQUIRED_COLUMNS) - set(data.columns))
    if missing:
        raise DatasetValidationError(f"Input is missing required columns: {', '.join(missing)}")
    frame = data.copy()
    if frame[list(REQUIRED_COLUMNS)].isna().any().any():
        raise DatasetValidationError("Required source columns contain missing values.")
    if not frame["Player"].isin(["w", "b"]).all():
        raise DatasetValidationError("Player values must be exactly 'w' or 'b'.")
    frame["GameNum"] = pd.to_numeric(frame["GameNum"], errors="raise").astype(int)
    frame["MoveNumber"] = pd.to_numeric(frame["MoveNumber"], errors="raise").astype(int)
    frame["CPL"] = pd.to_numeric(frame["CPL"], errors="raise")
    frame["ply_number"] = frame["MoveNumber"] * 2 + frame["Player"].map({"w": 0, "b": 1})
    if frame.duplicated(["GameNum", "ply_number"]).any():
        raise DatasetValidationError("Source contains duplicate game/ply keys.")
    frame = frame.sort_values(["GameNum", "ply_number"], kind="stable").reset_index(drop=True)
    frame["pre_fen"] = frame.groupby("GameNum", sort=False)["FEN"].shift(1)
    dropped = int(frame["pre_fen"].isna().sum())
    frame = frame.dropna(subset=["pre_fen"]).reset_index(drop=True)

    for row in frame.itertuples(index=False):
        try:
            board = chess.Board(row.pre_fen)
            expected_turn = chess.WHITE if row.Player == "w" else chess.BLACK
            if board.turn != expected_turn:
                raise DatasetValidationError(
                    f"Side to move mismatch at game {row.GameNum}, ply {row.ply_number}."
                )
            move = chess.Move.from_uci(row.MoveUCI)
            if move not in board.legal_moves:
                raise DatasetValidationError(
                    f"Illegal move at game {row.GameNum}, ply {row.ply_number}: {row.MoveUCI}."
                )
            board.push(move)
            if board.fen() != row.FEN:
                raise DatasetValidationError(
                    f"Post-move FEN mismatch at game {row.GameNum}, ply {row.ply_number}."
                )
        except ValueError as exc:
            raise DatasetValidationError(
                f"Invalid chess notation at game {row.GameNum}, ply {row.ply_number}: {exc}"
            ) from exc
    return frame, SampleSummary(frame["GameNum"].nunique(), len(frame), dropped)

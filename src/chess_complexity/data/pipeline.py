"""Chunked source loading and verified pre-move reconstruction."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import chess
import numpy as np
import pandas as pd

from chess_complexity.progress import PhaseProgress, ProgressCallback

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
    progress: ProgressCallback | None = None,
) -> pd.DataFrame:
    """Load complete games from a CSV without materialising the whole source."""

    validate_header(path)
    if random_sample:
        scan = PhaseProgress(progress, "scan_game_ids")
        scanned_rows = 0
        ids: set[int] = set()
        for chunk in _chunks(path, chunk_rows, ["GameNum"]):
            ids.update(pd.to_numeric(chunk["GameNum"], errors="raise").astype(int).tolist())
            scanned_rows += len(chunk)
            scan.update(scanned_rows, discovered_games=len(ids))
        scan.update(scanned_rows, force=True, discovered_games=len(ids))
        if games > len(ids):
            raise DatasetValidationError(f"Requested {games} games but source contains {len(ids)}.")
        selected = set(np.random.default_rng(seed).choice(sorted(ids), size=games, replace=False).tolist())
        selection = PhaseProgress(progress, "load_selected_games", scanned_rows)
        kept = []
        loaded_rows = 0
        for chunk in _chunks(path, chunk_rows):
            kept.append(chunk.loc[chunk["GameNum"].isin(selected)].copy())
            loaded_rows += len(chunk)
            selection.update(loaded_rows, sampled_games=len(selected))
    else:
        selected: set[int] = set()
        kept: list[pd.DataFrame] = []
        for chunk in _chunks(path, chunk_rows):
            values = pd.to_numeric(chunk["GameNum"], errors="raise").astype(int)
            for game_id in values.drop_duplicates():
                if len(selected) < games:
                    selected.add(int(game_id))
            kept.append(chunk.loc[values.isin(selected)].copy())
            # Continue to EOF: selected games may span non-adjacent source chunks.
        if len(selected) < games:
            raise DatasetValidationError(f"Requested {games} games but source ended after {len(selected)}.")
    data = pd.concat(kept, ignore_index=True)
    found = set(pd.to_numeric(data["GameNum"], errors="raise").astype(int).unique())
    if found != selected:
        raise DatasetValidationError("Sampling did not retain complete selected games.")
    if progress:
        progress({"phase": "sample_loaded", "sampled_games": len(found), "rows": len(data)})
    return data


def reconstruct_pre_move_positions(
    data: pd.DataFrame, *, progress: ProgressCallback | None = None, use_clock: bool = False,
) -> tuple[pd.DataFrame, SampleSummary]:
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
    if use_clock:
        from chess_complexity.features.clock import add_clock_features
        frame = add_clock_features(frame)
    frame["pre_fen"] = (
        frame["PreFEN"] if "PreFEN" in frame else frame.groupby("GameNum", sort=False)["FEN"].shift(1)
    )
    dropped = int(frame["pre_fen"].isna().sum())
    frame = frame.dropna(subset=["pre_fen"]).reset_index(drop=True)

    validation = PhaseProgress(progress, "validate_pre_move_fens", len(frame))
    for count, row in enumerate(frame.itertuples(index=False), 1):
        try:
            board = chess.Board(row.pre_fen)
            if not board.is_valid():
                raise DatasetValidationError("Invalid pre-move board.")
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
        if count % 1000 == 0 or count == len(frame):
            validation.update(count)
    return frame, SampleSummary(frame["GameNum"].nunique(), len(frame), dropped)

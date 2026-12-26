"""Raw pre-move FEN predictors at exact earlier plies within the same game."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

import chess
import numpy as np
import pandas as pd

from chess_complexity.config import HistoryConfig, KNOWN_FEN_FEATURE_GROUPS
from chess_complexity.features.fen import extract_fen_features, fen_feature_group_columns


@dataclass(frozen=True)
class HistoryPlan:
    """Resolved FEN groups in the order used for each historical position."""

    settings: HistoryConfig
    source_columns: tuple[str, ...]

    @classmethod
    def build(cls, settings: HistoryConfig, fen_columns: list[str]) -> HistoryPlan:
        # For use_all_features the caller records the checkpoint's actual groups.
        names = settings.historical_fen_feature_groups
        if not names or len(set(names)) != len(names) or set(names) - KNOWN_FEN_FEATURE_GROUPS:
            raise ValueError("Invalid resolved historical FEN groups.")
        mapping = fen_feature_group_columns(names)
        columns = tuple(col for group in mapping.values() for col in group)
        if (not columns or not set(columns).issubset(fen_columns)
                or (settings.use_all_features and list(columns) != fen_columns)):
            raise ValueError("Historical FEN groups disagree with the checkpoint's FEN columns.")
        return cls(settings, columns)

    @property
    def columns(self) -> list[str]:
        return [
            f"prev_{offset}_{name}"
            for offset in self.settings.offsets
            for name in ("available", *self.source_columns)
        ]

    def attach(self, rows: pd.DataFrame, source: pd.DataFrame) -> pd.DataFrame:
        """Look up exact keys in the full context, even when rows is a filtered sample."""
        for table in (source, rows):
            if (table["game_id"].isna().any() or table["ply_number"].isna().any()
                    or not pd.api.types.is_integer_dtype(table["ply_number"])):
                raise ValueError("History requires complete game IDs and integer ply numbers.")
        keys = pd.MultiIndex.from_frame(source[["game_id", "ply_number"]])
        if not keys.is_unique:
            raise ValueError("History requires unique game and ply keys.")
        if set(self.columns).intersection(rows.columns):
            raise ValueError("Historical columns already exist in the source rows.")
        # Only read allowlisted board features. A missing ply never shifts an older
        # position into its slot, even in a checkpoint containing sparse samples.
        values = source[list(self.source_columns)].to_numpy(dtype=float)
        width = 1 + len(self.source_columns)
        history = np.empty((len(rows), self.settings.previous_positions * width), dtype=float)
        plies = rows["ply_number"].to_numpy(dtype=np.int64)
        for index, offset in enumerate(self.settings.offsets):
            wanted = pd.MultiIndex.from_arrays([rows["game_id"], plies - offset])
            locations = keys.get_indexer(wanted)
            block = history[:, index * width:(index + 1) * width]
            block[:, 0] = locations >= 0
            block[:, 1:] = values[locations.clip(min=0)]
            block[locations < 0, 1:] = np.nan
        return pd.concat([rows, pd.DataFrame(history, index=rows.index, columns=self.columns)], axis=1)

    def for_position(self, fen: str, preceding: list[str]) -> tuple[pd.DataFrame, list[int]]:
        """Read consecutive pre-move boards, oldest first, keeping each board's own side to move."""
        boards = [chess.Board(value) for value in [*preceding, fen]]
        for before, after in pairwise(boards):
            if not before.is_valid() or not after.is_valid():
                raise ValueError("Invalid historical FEN.")
            for move in before.legal_moves:
                child = before.copy(stack=False)
                child.push(move)
                if child.fen() == after.fen():
                    break
            else:
                raise ValueError("Historical FENs must be consecutive legal positions, oldest first.")

        enabled = dict.fromkeys(self.settings.historical_fen_feature_groups, True)
        values = []
        missing = []
        for offset in self.settings.offsets:
            if offset > len(preceding):
                missing.append(offset)
                values.extend([0.0, *([np.nan] * len(self.source_columns))])
            else:
                record = extract_fen_features(preceding[-offset], enabled)
                values.append(1.0)
                values.extend(record[name] for name in self.source_columns)
        return pd.DataFrame([values], columns=self.columns, dtype=float), missing

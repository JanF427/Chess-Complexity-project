"""Build a complete-game source with a deterministic balanced model-row mask."""

from __future__ import annotations

import argparse
import heapq
import json
import os
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from chess_complexity.features.parsers import parse_clock_seconds

BANDS = ("accurate", "inaccuracy", "mistake", "blunder", "severe_blunder")
SELECTOR_COLUMN = "BalancedTrainingRow"


def _band_indices(values: pd.Series) -> np.ndarray:
    cpl = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    finite = np.isfinite(cpl)
    return np.select(
        [finite & (cpl < .3), finite & (cpl < 1.), finite & (cpl < 2.), finite & (cpl < 5.), finite],
        np.arange(len(BANDS)), default=-1,
    )


def _hash_keys(games: np.ndarray, moves: np.ndarray, players: np.ndarray, seed: int) -> np.ndarray:
    """Stable SplitMix64 priorities without Python's process-randomized hash."""
    values = (games.astype(np.uint64) << np.uint64(17)) ^ (moves.astype(np.uint64) << np.uint64(1))
    values ^= (players == "b").astype(np.uint64)
    values += np.uint64(seed) + np.uint64(0x9E3779B97F4A7C15)
    values = (values ^ (values >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    values = (values ^ (values >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return values ^ (values >> np.uint64(31))


def _eligible(chunk: pd.DataFrame, last_clock: dict[tuple[int, str], float]) -> np.ndarray:
    games = pd.to_numeric(chunk.GameNum, errors="raise").astype("int64")
    post = chunk.Clock.map(parse_clock_seconds)
    previous = post.groupby([games, chunk.Player], sort=False).shift()
    first = ~pd.DataFrame({"game": games, "player": chunk.Player}).duplicated()
    previous.loc[first] = [last_clock.get((int(game), player), np.nan)
                           for game, player in zip(games.loc[first], chunk.Player.loc[first], strict=True)]
    latest = ~pd.DataFrame({"game": games, "player": chunk.Player}).duplicated(keep="last")
    for game, player, value in zip(games[latest], chunk.Player[latest], post[latest], strict=True):
        last_clock[(int(game), player)] = value
    return previous.ge(30).to_numpy()


def _selected_keys(source: Path, heldout_games: set[int], target_per_band: int, seed: int, chunk_rows: int) -> set[tuple[int, int, str]]:
    heaps: list[list[tuple[int, int, int, str]]] = [[] for _ in BANDS]
    clocks: dict[tuple[int, str], float] = {}
    columns = ["GameNum", "MoveNumber", "Player", "Clock", "CPL"]
    for chunk in pd.read_csv(source, usecols=columns, chunksize=chunk_rows):
        eligible = _eligible(chunk, clocks)
        bands = _band_indices(chunk.CPL)
        games = pd.to_numeric(chunk.GameNum, errors="raise").to_numpy(dtype=np.int64)
        moves = pd.to_numeric(chunk.MoveNumber, errors="raise").to_numpy(dtype=np.int64)
        players = chunk.Player.to_numpy(dtype=str)
        priorities = _hash_keys(games, moves, players, seed)
        for index in np.flatnonzero(eligible & (bands >= 0)):
            game = int(games[index])
            if game in heldout_games:
                continue
            band = int(bands[index])
            row = (-int(priorities[index]), game, int(moves[index]), players[index])
            heap = heaps[band]
            if len(heap) < target_per_band:
                heapq.heappush(heap, row)
            elif row[0] > heap[0][0]:
                heapq.heapreplace(heap, row)
    missing = {BANDS[index]: target_per_band - len(heap) for index, heap in enumerate(heaps) if len(heap) < target_per_band}
    if missing:
        raise ValueError(f"Insufficient eligible rows for balanced selection: {missing}")
    return {(game, move, player) for heap in heaps for _, game, move, player in heap}


def _write_balanced_rows(source, output, selected, selected_games, heldout, chunk_rows):
    counts, rows = Counter(), 0
    clocks: dict[tuple[int, str], float] = {}
    first = True
    for chunk in pd.read_csv(source, chunksize=chunk_rows):
        games = pd.to_numeric(chunk.GameNum, errors="raise").astype("int64")
        eligible = _eligible(chunk, clocks)
        keep = games.isin(selected_games)
        if not keep.any():
            continue
        bands = _band_indices(chunk.CPL)
        moves = pd.to_numeric(chunk.MoveNumber, errors="raise").to_numpy(dtype=np.int64)
        players = chunk.Player.to_numpy(dtype=str)
        marker = np.fromiter(
            ((int(game), int(move), player) in selected or (int(game) in heldout and valid and band >= 0)
             for game, move, player, valid, band in zip(games, moves, players, eligible, bands, strict=True)),
            dtype=bool, count=len(chunk),
        )
        selected_chunk = chunk.loc[keep].copy()
        selected_chunk[SELECTOR_COLUMN] = marker[keep].astype("int8")
        for band in bands[marker]:
            counts[BANDS[int(band)]] += 1
        rows += len(selected_chunk)
        selected_chunk.to_csv(output, index=False, mode="w" if first else "a", header=first)
        first = False
    if first:
        raise ValueError("No complete games were selected.")
    return counts, rows


def build_complete_game_balanced_source(
    source: Path, outer_split: Path, output: Path, manifest: Path, *, target_per_band: int = 200_000,
    seed: int = 42, chunk_rows: int = 200_000,
) -> dict:
    """Write all plies for selected games; only marked rows are available to model training."""
    if output.resolve() == manifest.resolve():
        raise ValueError("Balanced CSV and manifest must use distinct paths.")
    for path in (output, manifest):
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Refusing to overwrite existing output: {path}")
    split = pd.read_csv(outer_split)
    if list(split.columns) != ["game_id", "preassigned_data_split"]:
        raise ValueError("Outer split must contain game_id and preassigned_data_split columns.")
    if split.game_id.duplicated().any() or not set(split.preassigned_data_split).issubset({"train", "calibration", "test"}):
        raise ValueError("Outer split is not a valid game assignment.")
    heldout = set(pd.to_numeric(
        split.loc[split.preassigned_data_split.isin(["calibration", "test"]), "game_id"], errors="raise"
    ).astype(int))
    selected = _selected_keys(source, heldout, target_per_band, seed, chunk_rows)
    selected_games = {game for game, _, _ in selected} | heldout
    output.parent.mkdir(parents=True, exist_ok=True)
    with (
        tempfile.TemporaryDirectory(prefix=".balanced-", dir=output.parent) as csv_staging,
        tempfile.TemporaryDirectory(prefix=".balanced-", dir=manifest.parent) as manifest_staging,
    ):
        staged_csv = Path(csv_staging) / output.name
        staged_manifest = Path(manifest_staging) / manifest.name
        counts, rows = _write_balanced_rows(source, staged_csv, selected, selected_games, heldout, chunk_rows)
        source_stat = source.stat()
        report = {
            "source": {"path": str(source.resolve()), "size_bytes": source_stat.st_size,
                       "modified_ns": source_stat.st_mtime_ns},
            "outer_split": str(outer_split.resolve()), "output": str(output.resolve()),
            "selector_column": SELECTOR_COLUMN, "minimum_pre_move_clock_seconds": 30,
            "seed": seed, "target_per_band": target_per_band, "selected_model_rows_by_band": dict(counts),
            "selected_complete_games": len(selected_games), "selected_complete_game_rows": rows,
            "heldout_games": len(heldout), "balanced_training_games": len(selected_games - heldout),
        }
        staged_manifest.write_text(json.dumps(report, indent=2), encoding="utf-8")
        # Windows rename is exclusive. On POSIX, link also refuses to replace a destination.
        publish = os.rename if os.name == "nt" else os.link
        staged_manifest_stat = staged_manifest.stat()
        publish(staged_manifest, manifest)
        try:
            publish(staged_csv, output)
        except OSError:
            if manifest.exists() and os.path.samestat(manifest.stat(), staged_manifest_stat):
                manifest.unlink()
            raise
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--outer-split", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--target-per-band", type=int, default=200_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--chunk-rows", type=int, default=200_000)
    args = parser.parse_args()
    print(json.dumps(build_complete_game_balanced_source(
        args.source, args.outer_split, args.output, args.manifest, target_per_band=args.target_per_band,
        seed=args.seed, chunk_rows=args.chunk_rows,
    ), indent=2))


if __name__ == "__main__":
    main()

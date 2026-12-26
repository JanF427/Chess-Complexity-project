"""Read a scored Maia CSV in bounded batches, preserving source games and mover POV."""

from __future__ import annotations

import csv
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from functools import partial
from itertools import islice
from types import SimpleNamespace

import numpy as np
import pandas as pd

from chess_complexity.config import FeatureConfig
from chess_complexity.data.pipeline import REQUIRED_COLUMNS, DatasetValidationError
from chess_complexity.maia.features import RATING_COLUMNS
from chess_complexity.maia.scored import extract_candidates, feature_groups


SOURCE_SPLIT = "source_split"
ELIGIBLE = "scored_eligible"
ENGINE = ("sf_engine_version", "sf_engine_sha256", "sf_limit_type", "sf_limit_value")
BASE = (*REQUIRED_COLUMNS, "Clock")
CONTEXT = ("pre_fen", "maia_status", "stockfish_status", "maia_move_count",
           "maia_retained_mass", "maia_omitted_mass")


def extraction_settings(extraction):
    """Replay the checkpoint's pre-move definitions without relying on a current TOML."""
    features = FeatureConfig(**extraction["scored_features"])
    bands = tuple(SimpleNamespace(**band) for band in extraction["scored_bands"])
    return SimpleNamespace(features=features, targets=SimpleNamespace(bands=bands))


def _sample(config, games, random_sample):
    """Choose whole games separately within the two source partitions."""
    partitions = {}
    sources = {}
    fields = ["GameNum", "GameID", "preassigned_data_split"]
    for chunk in pd.read_csv(config.paths.data_csv, usecols=fields, chunksize=config.chunk_rows):
        for game, source, split in chunk[fields].drop_duplicates().itertuples(index=False, name=None):
            if (not isinstance(game, int) or not isinstance(source, str) or not source.strip()
                    or split not in ("train", "test")
                    or sources.setdefault(source, game) != game
                    or partitions.setdefault(game, (source, split)) != (source, split)):
                raise DatasetValidationError("Invalid or conflicting scored CSV game identities or splits.")
    if games < 3:
        raise DatasetValidationError("Scored extraction needs at least three games.")
    n_test = min(games - 2, max(1, round(games * config.split.test_games / config.split.total_games)))
    rng = np.random.default_rng(config.game_pool_random_seed)
    chosen = {}
    for split, count in (("train", games - n_test), ("test", n_test)):
        pool = sorted(game for game, (_, role) in partitions.items() if role == split)
        if len(pool) < count:
            raise DatasetValidationError(f"Need {count} {split} games but the CSV supplies {len(pool)}.")
        ids = rng.choice(pool, size=count, replace=False) if random_sample else pool[:count]
        chosen.update((int(game), partitions[game]) for game in ids)
    return chosen


def _records(path, chosen, details):
    """Read scores as strings so mate +0 and -0 remain distinct. Never pass outcomes to predictors."""
    last = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        index = {name: i for i, name in enumerate(header)}
        slots = sum(name.startswith("maia_probability_") for name in header)
        candidate = [
            tuple(f"maia_{field}_{n}" for field in ("move", "probability", "score_type", "score_value"))
            for n in range(1, slots + 1)
        ]
        top = [f"sf_top_{field}_{n}" for n in range(1, 6) for field in ("move", "score_type", "score_value")]
        required = {*BASE, *CONTEXT, *ENGINE, *top, "preassigned_data_split", "ply_number"}
        required.update(name for pair in candidate for name in pair)
        if len(index) != len(header) or not slots or not required.issubset(index):
            raise DatasetValidationError(f"Invalid scored CSV header. Missing: {sorted(required - index.keys())}")
        for line, row in enumerate(reader, 2):
            if len(row) != len(header):
                raise DatasetValidationError(f"Incorrect scored CSV width at line {line}.")
            game = int(row[index["GameNum"]])
            if game not in chosen:
                continue
            if (row[index["GameID"]], row[index["preassigned_data_split"]]) != chosen[game]:
                raise DatasetValidationError(f"Game identity or partition changed at line {line}.")
            pre = row[index["pre_fen"]]
            ply = int(row[index["ply_number"]])
            status = row[index["stockfish_status"]]
            maia_status = row[index["maia_status"]]
            expected = int(row[index["MoveNumber"]]) * 2 + int(row[index["Player"]] == "b")
            if (ply != expected or (game in last and last[game] != (ply - 1, pre))
                    or (not pre and game in last)):
                raise DatasetValidationError(f"Inconsistent pre-move FEN or ply at line {line}.")
            last[game] = (ply, row[index["FEN"]])
            if (not pre and (maia_status, status) != ("missing_pre_fen", "missing_pre_fen")
                    or pre and (maia_status != "ok" or status not in ("ok", "failed"))):
                raise DatasetValidationError(f"Inconsistent scoring status at line {line}.")
            engine = {key: row[index[key]] for key in ENGINE}
            if not all(engine.values()) or details.setdefault("engine", engine) != engine:
                raise DatasetValidationError("Scored CSV has missing or inconsistent engine settings.")
            # Keep the first post-move clock until pre-move clocks have been reconstructed.
            base = tuple(row[index[key]] for key in BASE)
            metadata = (*base, pre or None, chosen[game][1], status == "ok")
            if status != "ok":
                details[status] += 1
                yield metadata, None
                continue
            count = int(row[index["maia_move_count"]])
            if not 1 <= count <= slots:
                raise DatasetValidationError(f"Invalid Maia move count at line {line}.")
            payload = {key: row[index[key]] for key in (*CONTEXT, *top)}
            for fields in candidate[:count]:
                payload.update((key, row[index[key]]) for key in fields)
            yield metadata, payload


def _convert(record, *, config, names):
    metadata, payload = record
    if payload is None or not names:
        return (*metadata, *([np.nan] * len(names)))
    try:
        values = extract_candidates(payload, config)
        return (*metadata, *(values[name] for name in names))
    except (ValueError, KeyError) as exc:
        raise DatasetValidationError(f"Game {metadata[0]}, FEN {payload['pre_fen']}: {exc}") from exc


def load_scored(config, games, random_sample, progress):
    chosen = _sample(config, games, random_sample)
    groups = feature_groups(config)
    names = [name for columns in groups.values() for name in columns]
    columns = [*BASE, "PreFEN", SOURCE_SPLIT, ELIGIBLE, *names]
    details = {"missing_pre_fen": 0, "failed": 0, "maia_provenance": "precomputed_csv",
               "maia_code_revision": None, "maia_weight_revision": None, "maia_weight_sha256": None}
    records = _records(config.paths.data_csv, chosen, details)
    convert = partial(_convert, config=config, names=names)
    workers = config.runtime.worker_threads
    chunks = []
    loaded = 0
    with (ProcessPoolExecutor(workers) if workers > 1 else nullcontext()) as pool:
        while batch := list(islice(records, min(4096, config.chunk_rows))):
            rows = pool.map(convert, batch, chunksize=32) if pool else map(convert, batch)
            chunks.append(pd.DataFrame.from_records(rows, columns=columns))
            loaded += len(batch)
            if progress:
                progress({"phase": "scored_candidates", "rows": loaded, "games": games})
    raw = pd.concat(chunks, ignore_index=True)
    raw["GameNum"] = raw["GameNum"].astype("int64")
    if set(raw.loc[raw[ELIGIBLE], "GameNum"]) != set(chosen):
        raise DatasetValidationError("Every sampled game must have at least one scored position.")
    details.update(source_rows=loaded, scored=int(raw[ELIGIBLE].sum()))
    groups["ratings"] = list(RATING_COLUMNS) if config.features.use_ratings else []
    return raw, groups, details


def add_ratings(frame):
    white = frame["Player"].eq("w")
    w, b = (pd.to_numeric(frame[key], errors="raise") for key in ("WhiteElo", "BlackElo"))
    if not (np.isfinite(w) & np.isfinite(b) & w.ge(0) & b.ge(0)).all():
        raise DatasetValidationError("Invalid Elo in scored input.")
    frame["mover_rating"] = w.where(white, b)
    frame["opponent_rating"] = b.where(white, w)
    frame["rating_difference"] = frame.mover_rating - frame.opponent_rating

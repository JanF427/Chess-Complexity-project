"""Stream complete game histories to an independent, key-aligned extension."""
import csv
import json
from itertools import groupby
from pathlib import Path
import time

import chess
import numpy as np
import pandas as pd

from chess_complexity.checkpoints import sha256_file
from chess_complexity.features.history56 import COLUMNS, GROUPS, history

KEY = ["GameID", "ply_number"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def run(directory, launch, config, update):
    start = time.monotonic()
    smoke = launch["mode"] == "history56-smoke"
    target = Path(launch["feature_extension"])
    reference = Path(launch["reference_run"])
    source = config.paths.data_csv
    update(dict(phase="checking_history_inputs"))
    seal = read(target/"complete.json")
    info = read(reference/"integration.json")
    require(info["inputs"] == seal and not info["smoke"], "Unmatched training reference")
    require(sha256_file(source) == seal["source_sha256"] and
            sha256_file(target/"targets.csv") == seal["targets_sha256"] and
            sha256_file(reference/"game_splits.csv") == info["split_sha256"], "Input drift")
    split = pd.read_csv(reference/"game_splits.csv", index_col="GameID")
    keys = pd.read_csv(target/"targets.csv", usecols=KEY)
    require(split.index.is_unique and len(keys) == seal["rows"] and
            not keys.duplicated().any(), "Invalid row identity")
    wanted = {k: set(v) for k, v in keys.groupby("GameID", sort=False).ply_number}
    require(sum(len(x) for x in wanted.values()) == len(keys), "Key mismatch")
    require(len(COLUMNS) == len(set(COLUMNS)) == 56, "Unexpected feature schema")
    manifest = dict(groups=GROUPS, source=seal["source_sha256"], targets=seal["targets_sha256"],
                    split=info["split_sha256"], smoke=smoke, chess=chess.__version__,
                    code={p.name: sha256_file(p) for p in (Path(__file__),
                          Path(__file__).parent/"features"/"history56.py",
                          Path(__file__).parent/"features"/"fen.py")})
    (directory/"history_manifest.json").write_text(json.dumps(manifest, indent=2))
    seen = set()
    buffer = []
    paths = []
    count = 0

    def flush():
        nonlocal count
        if not buffer:
            return
        frame = pd.DataFrame(buffer, columns=KEY+["history_plies"]+COLUMNS)
        frame = frame.astype(dict.fromkeys(COLUMNS, "float32"))
        require(frame[KEY].equals(keys.iloc[count:count+len(frame)].reset_index(drop=True)),
                "History order differs from corrected targets")
        require(not np.isinf(frame[COLUMNS].to_numpy(float)).any(), "Infinite history value")
        path = directory/f"history_{len(paths):04d}.pkl"
        frame.to_pickle(path)
        require(pd.read_pickle(path).equals(frame), "Batch verification failed")
        paths.append(path)
        count += len(frame)
        buffer.clear()
        update(dict(phase="history56", games=len(seen), rows=count, total=len(keys),
                    rows_per_second=count/(time.monotonic()-start)))
        if time.monotonic()-start > launch["benchmark_minutes"]*60:
            raise TimeoutError("History budget exceeded")

    with source.open(newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        require([header[i] for i in [1, 7, 8, 14, 15, 16]] ==
                ["GameID", "MoveUCI", "FEN", "pre_fen", "ply_number", "preassigned_data_split"],
                "Unexpected schema")
        for game, records in groupby(reader, lambda r: r[1]):
            require(game in split.index and game not in seen, "Game boundary mismatch")
            seen.add(game)
            expected = "test" if split.at[game, "partition"] == "test" else "train"
            rows = []
            for row in records:
                require(row[16] == expected, "Source split mismatch")
                rows.append((int(row[15]), row[14], row[7], row[8]))
            require(not rows[0][1] and rows[0][0] == 22, "Unexpected starting position")
            wanted_game = wanted.get(game, set())
            require(len(wanted_game) == split.at[game, "rows"], "Incorrect game size")
            for ply, depth, values in history(rows, wanted_game):
                buffer.append((game, ply, depth, *values))
            if len(buffer) >= 2048 or len(seen) == 5:
                flush()
            if smoke and len(seen) >= 12:
                break
    flush()
    require(smoke or (count == len(keys) and seen == set(split.index)), "Incomplete history")
    result = pd.concat((pd.read_pickle(p) for p in paths), ignore_index=True)
    require(result[KEY].equals(keys.iloc[:count]), "Final key mismatch")
    out = directory/"history56.pkl"
    result.to_pickle(out)
    require(pd.read_pickle(out).equals(result), "Final read-back failed")
    (directory/"complete.json").write_text(json.dumps(dict(rows=count, games=len(seen),
        features=len(COLUMNS), smoke=smoke, sha256=sha256_file(out),
        missing=result[COLUMNS].isna().sum().to_dict()), indent=2))
    update(dict(phase="verified", checkpoint=str(out), rows=count))
    return True

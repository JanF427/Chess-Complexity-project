"""Cross-fit board-only teachers from supplied scores, with no played-move inputs."""
import csv
import json
import multiprocessing as mp
import time
import shutil
from pathlib import Path
from itertools import islice

import numpy as np
import pandas as pd

from chess_complexity.checkpoints import sha256_file
from chess_complexity.features.board76 import GROUPS, HAND, MOVE, describe

N_FOLDS = 3
COLUMNS = HAND + GROUPS["R"] + GROUPS["S"]


def require(test, message):
    if not test:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def batched(rows, size):
    while batch := tuple(islice(rows, size)):
        yield batch


def folds(split, seed):
    train = sorted(split.index[split.partition == "train"])
    np.random.default_rng(seed).shuffle(train)
    return {game: i % N_FOLDS for i, game in enumerate(train)}


def inputs(source, base, targets, reference, output, smoke):
    info = read(reference/"integration.json")
    seal = read(targets/"complete.json")
    require((base/"complete.json").is_file(), "Missing extraction seal")
    require(info["inputs"] == seal and not info["smoke"], "Incorrect reference")
    for path, digest in [(source, seal["source_sha256"]),
                         (targets/"targets.csv", seal["targets_sha256"]),
                         (reference/"game_splits.csv", info["split_sha256"]),
                         (base/"feature_group_manifest.json", info["manifest_sha256"])]:
        require(sha256_file(path) == digest, f"Changed input {path}")
    split = pd.read_csv(reference/"game_splits.csv", index_col="GameID")
    require(split.index.is_unique and set(split.partition) ==
            {"train", "validation", "calibration", "test"}, "Split drift")
    assignment = folds(split, info["seed"])
    split["fold"] = [assignment.get(k, -1) for k in split.index]
    split.to_csv(output/"game_folds.csv")
    keys = pd.read_csv(targets/"targets.csv", usecols=["GameID", "ply_number"])
    require(not keys.duplicated().any() and len(keys) == seal["rows"], "Bad target keys")
    counts = keys.GameID.value_counts().reindex(split.index, fill_value=0)
    require((counts == split.rows).all() and counts.sum() == len(keys), "Wrong game roster")
    import lightgbm as lgb
    import chess
    record = dict(versions=[lgb.__version__, chess.__version__, np.__version__, pd.__version__],
                  groups=GROUPS, move_columns=MOVE, source=seal["source_sha256"],
                  targets=seal["targets_sha256"], split=info["split_sha256"], smoke=smoke,
                  folds_sha256=sha256_file(output/"game_folds.csv"),
                  maia="Supplied probabilities only. Upstream code and weights unknown.",
                  code={p.name: sha256_file(p) for p in (Path(__file__),
                        Path(__file__).parent.parent/"features"/"board76.py",
                        Path(__file__).parent.parent/"features"/"fen.py")})
    (output/"manifest.json").write_text(json.dumps(record, indent=2))
    return keys, assignment


def examples(source, keys, assignment, smoke):
    pending = iter(keys.itertuples(index=False, name=None))
    expected = next(pending, None)
    taken = dict.fromkeys(range(-1, N_FOLDS), 0)
    with source.open(newline="") as stream:
        for row in csv.DictReader(stream):
            game = row["GameID"]
            key = game, int(row["ply_number"])
            if key != expected:
                continue
            expected = next(pending, None)
            fold = assignment.get(game, -1)
            if smoke and taken[fold] >= 32:
                continue
            taken[fold] += 1
            policy, scores = {}, {}
            # Never collect supervision for reserved games.
            if fold >= 0:
                for prefix, n in [("maia", int(row["maia_move_count"])), ("sf_top", 5)]:
                    for i in range(1, n+1):
                        move = row[f"{prefix}_move_{i}"]
                        if not move:
                            continue
                        if prefix == "maia":
                            policy[move] = float(row[f"maia_probability_{i}"])
                        kind = row[f"{prefix}_score_type_{i}"]
                        v = int(row[f"{prefix}_score_value_{i}"])
                        require(kind == "cp" or (kind == "mate" and v < 0), "Unexpected mate")
                        score = v if kind == "cp" else -np.inf
                        require(scores.setdefault(move, score) == score, "Inconsistent teacher")
                require(.94999 <= sum(policy.values()) <= 1.00001, "Policy mass")
                best = max(scores.values())
                require(-500 < best < 500, "Incorrect reference score")
                scores = {m: min(1000, best-v) for m, v in scores.items()}
            yield key, fold, row["pre_fen"], policy, scores
            if smoke and min(taken.values()) == 32:
                return
    require(expected is None and not smoke, "Missing source rows or incomplete smoke")


def extract_batch(task):
    path, rows, reuse = task
    if reuse is not None:
        previous, count, moves, digest, table_digest = reuse
        table = previous.with_suffix(".csv")
        if (previous.is_file() and table.is_file() and len(rows) == count
                and sha256_file(previous) == digest and sha256_file(table) == table_digest):
            shutil.copyfile(previous, path)
            shutil.copyfile(table, path.with_suffix(".csv"))
            return count, moves, digest, table_digest
    pos, moves, matrices, supervision = [], [], [], []
    for (game, ply), fold, fen, policy, scores in rows:
        features, legal, matrix = describe(fen)
        require(scores.keys() <= set(legal) and policy.keys() <= set(legal), "Illegal teacher move")
        moves.extend(legal)
        matrices.append(matrix)
        supervision.extend((policy.get(u, np.nan), scores.get(u, np.nan)) for u in legal)
        pos.append((game, ply, fold, len(legal), *features.values()))
    frame = pd.DataFrame(pos, columns=["GameID", "ply_number", "fold", "count", *HAND])
    frame.to_csv(path.with_suffix(".csv"), index=False)
    np.savez(path, x=np.concatenate(matrices), teacher=np.asarray(supervision, np.float32),
             moves=np.asarray(moves, dtype="S5"), fold=np.repeat(frame.fold.to_numpy(np.int8),
                                                                  frame["count"].to_numpy()))
    return len(rows), len(moves), sha256_file(path), sha256_file(path.with_suffix(".csv"))


def train_models(paths, out, held, smoke, threads, update):
    import lightgbm as lgb

    # Unknown probabilities and unknown evaluations are never filled with zero.
    # A separate inclusion classifier estimates whether Maia retained the move.
    models = {}
    for kind in ("retained", "logprob", "loss", "band"):
        update(dict(phase="distillation", fold=held, teacher=kind))
        xs, ys = [], []
        for path in paths:
            with np.load(path) as d:
                f = d["fold"]
                mask = (f >= 0) & (f != held)
                t = d["teacher"][:, int(kind in ("loss", "band"))]
                if kind != "retained":
                    mask &= np.isfinite(t)
                if mask.any():
                    xs.append(d["x"][mask])
                    ys.append(t[mask])
        y = np.concatenate(ys)
        params = dict(num_threads=threads, num_leaves=31, learning_rate=.1, verbosity=-1,
                      seed=42, max_bin=63, force_col_wise=True, objective="regression")
        if kind == "retained":
            y = np.isfinite(y).astype(int)
            params["objective"] = "binary"
        elif kind == "logprob":
            y = np.log(np.maximum(y, 1e-10))
        elif kind == "band":
            y = np.digitize(y, [30, 100, 200, 500])
            params.update(objective="multiclass", num_class=5)
        else:
            y = y/100
        x = np.concatenate(xs)
        del xs, ys
        dataset = lgb.Dataset(x, label=y, feature_name=MOVE)
        model = lgb.train(params, dataset, num_boost_round=2 if smoke else 80)
        file = out/f"fold_{held}_{kind}.txt"
        model.save_model(str(file))
        models[kind] = lgb.Booster(model_file=str(file))
        np.testing.assert_allclose(models[kind].predict(x[:10]), model.predict(x[:10]))
        del dataset, model, x, y
    return models


def aggregate(x, counts, pred):
    # Approximate retained-policy preference, normalized over legal moves.
    mass = np.maximum(1e-12, pred["retained"]*np.exp(np.clip(pred["logprob"], -30, 0)))
    loss = np.clip(pred["loss"], 0, 10)
    band = pred["band"]
    counter = (x[:, MOVE.index("retreat")] > 0) | (x[:, MOVE.index("center")] < 0)
    unsafe = x[:, MOVE.index("risk")] > 0
    capture = x[:, MOVE.index("capture")]
    result = []
    start = 0
    for n in counts:
        sl = slice(start, start+n)
        p = mass[sl]/mass[sl].sum()
        order = np.argsort(-p, kind="stable")
        entropy = -p@np.log(p)
        mean = p@loss[sl]
        result.append([p.max(), p[order[:3]].sum(), entropy, np.exp(entropy),
                       p.max()-p[order[1:2]].sum(), p@unsafe[sl], p@capture[sl], p@counter[sl],
                       mean, np.sqrt(p@(loss[sl]-mean)**2), loss[sl][order[0]], *(p@band[sl])])
        start += n
    require(start == len(x), "Move offsets mismatch")
    return np.asarray(result)


def infer(models, x, counts, threads=1):
    return aggregate(x, counts, {k: model.predict(x, num_threads=threads)
                                 for k, model in models.items()})


def reuse_batches(directory, previous, paths):
    reuse = {}
    if previous:
        root = Path(previous)
        require(read(root/"manifest.json") == read(directory/"manifest.json"), "Incompatible resume")
        with (root/"batches.csv").open(newline="") as stream:
            for row in csv.reader(stream):
                if len(row) == 5:
                    name, count, moves, digest, table_digest = row
                    reuse[name] = (root/name, int(count), int(moves), digest, table_digest)
    return [reuse.get(p.name) for p in paths]


def run(directory, launch, config, update):
    report = update
    deadline = time.monotonic() + 60*launch["benchmark_minutes"]

    def update(event):
        report(event)
        if time.monotonic() > deadline:
            raise TimeoutError("Board76 budget exhausted at stage boundary")

    smoke = launch["mode"] == "board76-smoke"
    workers = launch["extraction_workers"]
    source = config.paths.data_csv
    update(dict(phase="checking_inputs"))
    keys, assignment = inputs(source, Path(launch["checkpoint"]), Path(launch["feature_extension"]),
                              Path(launch["reference_run"]), directory, smoke)
    total = 128 if smoke else len(keys)
    size = 32 if smoke else 512
    paths = [directory/f"moves_{i:04}.npz" for i in range((total+size-1)//size)]
    reuse = reuse_batches(directory, launch.get("baseline_run"), paths)
    rows = examples(source, keys, assignment, smoke)
    start = time.monotonic()
    hashes = []
    positions = moves = 0
    with mp.get_context("spawn").Pool(min(workers, len(paths))) as pool:
        with (directory/"batches.csv").open("x", newline="") as log:
            writer = csv.writer(log)
            for path, stats in zip(paths, pool.imap(extract_batch,
                                    zip(paths, batched(rows, size), reuse, strict=True)), strict=True):
                hashes.append(stats[2:])
                writer.writerow([path.name, *stats])
                log.flush()
                positions += stats[0]
                moves += stats[1]
                update(dict(phase="move_features", rows=positions, total=total, moves=moves,
                            rows_per_second=positions/(time.monotonic()-start)))
    require(positions == total, "Incomplete move table")
    frames = []
    for path, (digest, table_digest) in zip(paths, hashes, strict=True):
        table = path.with_suffix(".csv")
        require(sha256_file(path) == digest and sha256_file(table) == table_digest, "Batch drift")
        part = pd.read_csv(table)
        expected = np.array([assignment.get(g, -1) for g in part.GameID])
        require(np.array_equal(part.fold, expected), "Position fold drift")
        with np.load(path) as d:
            require(np.array_equal(d["fold"], np.repeat(expected, part["count"].to_numpy())),
                    "Move fold drift")
            require(np.isnan(d["teacher"][d["fold"] < 0]).all(), "Reserved labels")
        frames.append(part)
    frame = pd.concat(frames, ignore_index=True)
    require(not frame.duplicated(["GameID", "ply_number"]).any(), "Duplicate key")
    if not smoke:
        require(frame[["GameID", "ply_number"]].equals(keys), "Feature row drift")
    learned = np.full((len(frame), 16), np.nan)
    fidelity = []
    for held in [*range(N_FOLDS), -1]:
        sums = np.zeros(5)
        models = train_models(paths, directory, held, smoke, workers, update)
        offset = 0
        for i, (path, part) in enumerate(zip(paths, frames, strict=True)):
            mask = part.fold.to_numpy() == held
            counts = part["count"].to_numpy()
            if mask.any():
                with np.load(path) as d:
                    chosen = np.repeat(mask, counts)
                    x = d["x"][chosen]
                    teacher = d["teacher"][chosen]
                pred = {k: model.predict(x, num_threads=workers) for k, model in models.items()}
                learned[offset+np.flatnonzero(mask)] = aggregate(x, counts[mask], pred)
                if held >= 0:
                    kept = np.isfinite(teacher[:, 0])
                    scored = np.isfinite(teacher[:, 1])
                    mass = np.maximum(1e-12, pred["retained"]*np.exp(np.clip(pred["logprob"], -30, 0)))
                    starts = np.cumsum(counts[mask])-counts[mask]
                    mass /= np.repeat(np.add.reduceat(mass, starts), counts[mask])
                    err = np.abs(np.clip(pred["loss"][scored], 0, 10)-teacher[scored, 1]/100)
                    bands = np.digitize(teacher[scored, 1], [30, 100, 200, 500])
                    nll = -np.log(np.maximum(1e-12, pred["band"][scored, bands]))
                    sums += [kept.sum(), np.abs(mass[kept]-teacher[kept, 0]).sum(),
                             scored.sum(), err.sum(), nll.sum()]
            offset += len(part)
            if i % 50 == 0:
                update(dict(phase="predicting", fold=held, batches=i+1, total=len(paths)))
        if held >= 0:
            fidelity.append(dict(fold=held, retained_probability_mae=sums[1]/sums[0],
                                 scored_loss_mae=sums[3]/sums[2], scored_log_loss=sums[4]/sums[2]))
            pd.DataFrame(fidelity).to_csv(directory/"fidelity.csv", index=False)
    frame[GROUPS["R"]+GROUPS["S"]] = learned
    result = frame[["GameID", "ply_number", *COLUMNS]]
    require(np.isfinite(result[COLUMNS].to_numpy()).all(), "Nonfinite predictors")
    np.testing.assert_allclose(learned[:, -5:].sum(axis=1), 1, atol=1e-6)
    path = directory/"board76.pkl"
    result.to_pickle(path)
    require(pd.read_pickle(path).equals(result), "Read-back failed")
    (directory/"complete.json").write_text(json.dumps(dict(rows=total, moves=moves,
        sha256=sha256_file(path), features=len(COLUMNS), smoke=smoke,
        models={p.name: sha256_file(p) for p in directory.glob("fold_*.txt")})))
    update(dict(phase="verified", checkpoint=str(path), rows=total))
    return True

"""Supervised validation-only LightGBM comparisons on the frozen 390-column export."""
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, log_loss

from chess_complexity.checkpoints import sha256_file

PLAN = ("A", "AC", "ACB", "ACBD", "ACBDE", "ACBDEH", "ACBDEHI",
        "ACBDEHIJ", "ACBDEHIJF", "I", "HI", "EHIJ", "BCDEFHIJ")
CLASSES = ["accurate", "inaccuracy", "mistake", "blunder", "severe_blunder"]
KEY = ["GameID", "ply_number"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def partition(source, seed):
    # Include games with no eligible positions. Only inspect the fixed CSV prefix.
    games = {}
    with source.open("rb") as stream:
        header = next(stream).split(b",")
        require(header[1] == b"GameID" and header[16] == b"preassigned_data_split", "CSV schema")
        for line in stream:
            fields = line.split(b",", 17)
            game, split = fields[1], fields[16]
            require(games.setdefault(game, split) == split, "Overlapping source splits")
    ids = sorted(k.decode() for k, v in games.items() if v == b"train")
    test = sorted(k.decode() for k, v in games.items() if v == b"test")
    require((len(ids), len(test), len(games)) == (25000, 5000, 30000), "Unexpected roster")
    np.random.default_rng(seed).shuffle(ids)
    return pd.Series(["train"]*20000 + ["validation"]*2500 + ["calibration"]*2500 +
                     ["test"]*5000, index=ids+test, name="partition").rename_axis("GameID")


def labels(targets, roster):
    split = targets.GameID.map(roster)
    require(split.notna().all() and not targets.duplicated(KEY).any(), "Invalid target keys")
    expected = np.where(split == "test", "test", "train")
    require((targets.preassigned_data_split == expected).all(), "Split drift")
    loss = targets.cpl_recalculated.to_numpy()
    classes = np.searchsorted([.3, 1, 2, 5], loss, side="right")
    require(np.isfinite(loss).all() and (loss >= 0).all() and
            np.array_equal(np.minimum(loss, 10), targets.regression_cpl_capped) and
            np.array_equal(np.array(CLASSES)[classes], targets.class_recalculated),
            "Corrected targets disagree")
    return split, classes, np.log1p(np.minimum(loss, 10))


def prepare(directory, launch, config, update, smoke):
    base = Path(launch["checkpoint"])
    side = Path(launch["targets_dir"])
    meta = read(side/"complete.json")
    manifest = read(base/"feature_group_manifest.json")
    log = base.with_suffix(".log")
    source = config.paths.data_csv
    require((config.paths.project_root/meta["checkpoint"]).resolve() == base and
            meta["source_sha256"] == manifest["sha256"] == sha256_file(source) and
            meta["extract_log_sha256"] == sha256_file(log) and
            meta["targets_sha256"] == sha256_file(side/"targets.csv") and
            meta["excluded_sha256"] == sha256_file(side/"excluded.csv"), "Input identity mismatch")
    groups = manifest["groups"]
    columns = sum(groups.values(), [])
    require(list(groups) == list("ABCDEFHIJ") and len(set(columns)) == len(columns) == 390
            and columns == pd.read_csv(base/"feature_columns.csv").column.tolist(),
            "Invalid feature manifest")
    roster = partition(source, config.split.random_seed)
    targets = pd.read_csv(side/"targets.csv", usecols=KEY+["preassigned_data_split",
                          "cpl_recalculated", "class_recalculated", "regression_cpl_capped"])
    split, classes, regression = labels(targets, roster)
    roster.to_frame().join(targets.GameID.value_counts().rename("rows")).fillna(0).to_csv(
        directory/"game_splits.csv")
    rejected = pd.read_csv(side/"excluded.csv")
    keys = pd.MultiIndex.from_frame(targets[KEY])
    excluded = pd.MultiIndex.from_frame(rejected[KEY])
    require(len(keys) == meta["rows"] and excluded.is_unique and not keys.isin(excluded).any(),
            "Invalid exclusions")
    selected = np.full(len(keys), -1, dtype=int)
    indices = []
    for name in ("train", "validation"):
        ids = np.flatnonzero(split == name)
        indices.append(ids[:8000] if smoke else ids)
    active = np.concatenate(indices)
    selected[active] = np.arange(len(active))
    matrix = np.empty((len(active), len(columns)), dtype=np.float32)
    seen = np.zeros(len(keys), bool)
    removed = np.zeros(len(excluded), bool)
    batches = [s.split() for s in log.read_text().splitlines() if not s.startswith("starting")]
    for i, (number, _, _, digest) in enumerate(batches):
        path = base/f"part_{i:04}.pkl"
        require(i == int(number) and digest == sha256_file(path), "Batch integrity failure")
        frame = pd.read_pickle(path)
        require(frame.columns.tolist() == KEY+["preassigned_data_split", "pre_fen", "CPL"]+columns,
                "Unexpected predictor order")
        batch = pd.MultiIndex.from_frame(frame[KEY])
        loc = keys.get_indexer(batch)
        gone = excluded.get_indexer(batch[loc < 0])
        valid = loc[loc >= 0]
        require(batch.is_unique and (gone >= 0).all() and not removed[gone].any()
                and not seen[valid].any(), "Duplicate or unmatched position")
        require(np.array_equal(frame.preassigned_data_split.to_numpy()[loc >= 0],
                               targets.preassigned_data_split.to_numpy()[valid]), "Row split drift")
        removed[gone] = True
        seen[valid] = True
        dest = selected[valid]
        matrix[dest[dest >= 0]] = frame.iloc[np.flatnonzero(loc >= 0)[dest >= 0], 5:].to_numpy(
            dtype=np.float32)
        if i % 100 == 0:
            update(dict(phase="joining", batches=i+1, total=len(batches)))
    require(seen.all() and removed.all() and not np.isinf(matrix).any(), "Incomplete join")
    info = dict(inputs=meta, columns=columns, groups=groups, plan=PLAN, classes=CLASSES,
                smoke=smoke, rows=split.value_counts().to_dict(), used=list(map(len, indices)),
                lightgbm=lgb.__version__, seed=config.split.random_seed,
                manifest_sha256=sha256_file(base/"feature_group_manifest.json"),
                split_sha256=sha256_file(directory/"game_splits.csv"))
    (directory/"integration.json").write_text(json.dumps(info, indent=2))
    targets.iloc[indices[1]][KEY].to_csv(directory/"validation_keys.csv", index=False)
    return matrix, classes[active], regression[active], len(indices[0]), groups, columns


def metrics(y, p, actual, prediction):
    truth = np.eye(5)[y]
    result = dict(log_loss=log_loss(y, p, labels=range(5)),
                  brier=np.mean(np.sum((p-truth)**2, axis=1)),
                  macro_f1=f1_score(y, p.argmax(1), average="macro"),
                  blunder_or_worse_ap=average_precision_score(y >= 3, p[:, 3:].sum(1)),
                  mae=np.abs(actual-prediction).mean(),
                  rmse=np.sqrt(np.mean((actual-prediction)**2)))
    for i, name in enumerate(CLASSES):
        result[name+"_ap"] = average_precision_score(truth[:, i], p[:, i])
        bins = np.minimum((10*p[:, i]).astype(int), 9)
        result[name+"_ece"] = np.abs(np.bincount(bins, truth[:, i]-p[:, i])).sum()/len(y)
    return result


def run_stepwise(directory, launch, config, update):
    smoke = launch["mode"] == "stepwise-smoke"
    deadline = time.monotonic()+launch["benchmark_minutes"]*60
    update(dict(phase="checking_inputs", checkpoint=launch["checkpoint"]))
    reference = read(Path(launch["baseline_run"])/"training_config.json")
    params = {}
    for kind in ("classification", "regression"):
        options = reference[kind+"_parameters"].copy()
        options.pop("fitted_booster_parameters", None)
        options["n_jobs"] = config.runtime.worker_threads
        if smoke:
            options["n_estimators"] = 2
        params[kind] = options
    (directory/"parameters.json").write_text(json.dumps(params, indent=2))
    x, y, z, n, groups, columns = prepare(directory, launch, config, update, smoke)
    results = []
    for index, code in enumerate(PLAN, 1):
        name = f"M{index:02}"
        folder = directory/name
        folder.mkdir()
        # Keep the frozen extraction order even when groups were introduced out of order.
        names = [c for k, features in groups.items() if k in code for c in features]
        (folder/"features.json").write_text(json.dumps(names))
        data = x[:, [columns.index(c) for c in names]]
        predictions = {}
        for kind, model, target in (("classification", lgb.LGBMClassifier, y),
                                    ("regression", lgb.LGBMRegressor, z)):
            def report(env):
                if time.monotonic() > deadline:
                    raise TimeoutError("Stepwise budget exhausted")
                if env.iteration % 20 == 0:
                    update(dict(phase=kind, model=name, features=len(names), groups=code,
                                round=env.iteration+1, total=env.end_iteration))
            update(dict(phase=kind, model=name, features=len(names), groups=code, round=0))
            fitted = model(**params[kind]).fit(data[:n], target[:n], feature_name=names,
                                               callbacks=[report])
            path = folder/(kind+".txt")
            fitted.booster_.save_model(str(path))
            restored = lgb.Booster(model_file=str(path))
            require(restored.feature_name() == names, "Reloaded feature order mismatch")
            pred = restored.predict(data[n:], num_threads=config.runtime.worker_threads)
            np.testing.assert_allclose(pred[:32], fitted.booster_.predict(data[n:n+32]))
            predictions[kind] = pred
            del fitted, restored
        p = predictions["classification"]
        estimate = np.clip(np.expm1(predictions["regression"]), 0, 10)
        np.testing.assert_allclose(p.sum(axis=1), 1)
        np.savez(folder/"validation.npz", probabilities=p, cpl=estimate)
        results.append(dict(model=name, groups=code, features=len(names),
                            **metrics(y[n:], p, np.expm1(z[n:]), estimate)))
        pd.DataFrame(results).to_csv(directory/"validation.csv", index=False)
        update(dict(phase="validated", model=name, completed=index, total=len(PLAN)))
        del data
    update(dict(phase="suite_complete", comparison=str(directory/"validation.csv")))
    return True

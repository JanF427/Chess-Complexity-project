"""Supervised validation-only LightGBM comparisons on the frozen complexity groups."""
import json
import shutil
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, log_loss

from chess_complexity.checkpoints import sha256_file

BOARD = "ALMNOPQ"
DYNAMIC = BOARD + "TUVWXY"
ALL = DYNAMIC + "RS"
PLAN = (
    "A", *("A"+g for g in "LMNOPQ"), BOARD, "LMNOPQ",
    *(BOARD+g for g in "TUVWXY"), DYNAMIC, "TUVWXY",
    BOARD+"R", BOARD+"S", BOARD+"RS", DYNAMIC+"R", DYNAMIC+"S", ALL, "RS",
    *(base+context for base in (BOARD, DYNAMIC) for context in ("C1", "C2", "C1C2")),
    ALL+"C1C2", "C1C2",
)
COUNTS = (318,330,328,330,326,328,326,378,60,388,390,386,388,386,386,434,56,
          386,386,394,442,442,450,16,381,384,387,437,440,443,459,9)
DIRECT = {f"E{i}": ALL+"C1C2"+extra for i, extra in enumerate(("BD","E","BDE","H"), 33)}
DIRECT_PAIRS = ("E31 E33", "E31 E34", "E31 E35", "E31 E36",
                "E33 E35", "E34 E35", "E35 E36", "E36 M09")
CLASSES = ["accurate", "inaccuracy", "mistake", "blunder", "severe_blunder"]
KEY = ["GameID", "ply_number"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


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
    reference = Path(launch["reference_run"])
    previous = read(reference/"launch.json")
    prior = read(reference/"integration.json")
    base = Path(previous["checkpoint"])
    side = Path(previous["targets_dir"])
    board = Path(launch["feature_extension"])
    history = Path(launch["history_extension"])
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
    split_path = reference/"game_splits.csv"
    require(not prior["smoke"] and prior["inputs"] == meta and prior["classes"] == CLASSES
            and sha256_file(split_path) == prior["split_sha256"]
            and sha256_file(base/"feature_group_manifest.json") == prior["manifest_sha256"],
            "Reference drift")
    shutil.copyfile(split_path, directory/"game_splits.csv")
    roster = pd.read_csv(split_path, index_col="GameID").partition
    require(roster.index.is_unique and roster.value_counts().to_dict() ==
            dict(train=20000, validation=2500, calibration=2500, test=5000), "Invalid roster")
    restricted = dict(A=groups["A"], C1=groups["C"][:3], C2=groups["C"][3:])
    direct = launch["mode"].startswith("direct4")
    if direct:
        restricted.update({k: groups[k] for k in "BDEH"})
    width = 505 if direct else 459
    base_indices = [5+columns.index(c) for c in sum(restricted.values(), [])]
    targets = pd.read_csv(side/"targets.csv", usecols=KEY+["preassigned_data_split",
                          "cpl_recalculated", "class_recalculated", "regression_cpl_capped"])
    split, classes, regression = labels(targets, roster)
    require(split.value_counts().to_dict() == prior["rows"], "Incorrect population")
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
    matrix = np.empty((len(active), width), dtype=np.float32)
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
        matrix[dest[dest >= 0], :len(base_indices)] = frame.iloc[np.flatnonzero(loc >= 0)[dest >= 0], base_indices].to_numpy(
            dtype=np.float32)
        if i % 100 == 0:
            update(dict(phase="joining", batches=i+1, total=len(batches)))
    require(seen.all() and removed.all() and not np.isinf(matrix[:, :len(base_indices)]).any(), "Incomplete join")
    update(dict(phase="extension_checks"))
    offset = len(base_indices)
    seals = {}
    for folder, filename, manifest_name, letters in (
        (board, "board76", "manifest.json", "LMNOPQRS"),
        (history, "history56", "history_manifest.json", "TUVWXY"),
    ):
        ext = read(folder/manifest_name)
        seal = read(folder/"complete.json")
        file = folder/(filename+".pkl")
        require(not ext["smoke"] and not seal["smoke"] and seal["rows"] == len(keys)
                and ext["split"] == prior["split_sha256"] and ext["targets"] == meta["targets_sha256"]
                and ext["source"] == meta["source_sha256"] and sha256_file(file) == seal["sha256"]
                and "".join(ext["groups"]) == letters, "Extension identity mismatch")
        seals[filename] = seal["sha256"]
        data = pd.read_pickle(file)
        names = sum(ext["groups"].values(), [])
        require(len(names) == seal["features"] and data[KEY].equals(targets[KEY]) and
                data.columns.tolist() == KEY + (["history_plies"] if folder == history else []) + names,
                "Extension key or column drift")
        if folder == history:
            depth = data.history_plies.to_numpy()[active]
            require(np.array_equal(depth, np.minimum(7, targets.ply_number.to_numpy()[active]-23)),
                    "History depth mismatch")
        else:
            verify_folds(board, roster, ext, prior["seed"])
            require(np.allclose(data[names[-5:]].sum(axis=1), 1), "Invalid band mass")
        restricted.update(ext["groups"])
        matrix[:, offset:offset+len(names)] = data.iloc[active, -len(names):].to_numpy(np.float32)
        offset += len(names)
        del data
    groups = restricted
    columns = sum(groups.values(), [])
    require(offset == len(set(columns)) == width and not np.isinf(matrix).any(), "Extension drift")
    require([len(feature_names(groups, code)) for code in PLAN] == list(COUNTS), "Invalid plan")
    audit(matrix[:len(indices[0])], columns, directory, smoke)
    original_keys = pd.read_csv(reference/"validation_keys.csv")
    require(original_keys.equals(targets.loc[split == "validation", KEY].reset_index(drop=True)),
            "M09 validation keys drift")
    with np.load(reference/"M09"/"validation.npz") as saved:
        p, estimate = saved["probabilities"], saved["cpl"]
        require(p.shape == (len(original_keys), 5) and estimate.shape == (len(original_keys),)
                and np.isfinite(estimate).all() and (p >= 0).all() and np.allclose(p.sum(1), 1),
                "M09 prediction mismatch")
        idx = np.flatnonzero(split == "validation")
        old = pd.read_csv(reference/"validation.csv").set_index("model").loc["M09"]
        for metric, value in metrics(classes[idx], p, np.expm1(regression[idx]), estimate).items():
            require(np.isclose(old[metric], value), f"M09 metric mismatch: {metric}")
        np.savez(directory/"reference_predictions.npz", probabilities=p[:len(indices[1])],
                 cpl=estimate[:len(indices[1])])
    if direct:
        baseline = Path(launch["baseline_run"])
        previous_info = read(baseline/"integration.json")
        require(not previous_info["smoke"] and previous_info["extensions"] == seals
                and previous_info["inputs"] == meta and previous_info["split_sha256"] == prior["split_sha256"]
                and read(baseline/"parameters.json") == read(reference/"parameters.json")
                and read(baseline/"E31"/"features.json") == feature_names(groups, ALL+"C1C2")
                and original_keys.equals(pd.read_csv(baseline/"validation_keys.csv")),
                "E31 baseline drift")
        require([len(feature_names(groups, code)) for code in DIRECT.values()] ==
                [483,471,495,469], "Unexpected direct feature counts")
        with np.load(baseline/"E31"/"validation.npz") as saved:
            p, estimate = saved["probabilities"], saved["cpl"]
            old = pd.read_csv(baseline/"validation.csv").set_index("model").loc["E31"]
            for metric, value in metrics(classes[idx], p, np.expm1(regression[idx]), estimate).items():
                require(np.isclose(old[metric], value), f"E31 metric mismatch: {metric}")
            (directory/"E31").mkdir()
            np.savez(directory/"E31"/"validation.npz", probabilities=p[:len(indices[1])],
                     cpl=estimate[:len(indices[1])])
    info = dict(extensions=seals, inputs=meta, columns=columns, groups=groups, plan=DIRECT if direct else PLAN, classes=CLASSES,
                smoke=smoke, rows=split.value_counts().to_dict(), used=list(map(len, indices)),
                lightgbm=lgb.__version__, seed=config.split.random_seed,
                manifest_sha256=sha256_file(base/"feature_group_manifest.json"),
                split_sha256=sha256_file(directory/"game_splits.csv"))
    (directory/"integration.json").write_text(json.dumps(info, indent=2))
    targets.iloc[indices[1]][KEY].to_csv(directory/"validation_keys.csv", index=False)
    if not smoke:
        require(sha256_file(directory/"validation_keys.csv") ==
                sha256_file(reference/"validation_keys.csv"), "Validation drift")
    return matrix, classes[active], regression[active], len(indices[0]), groups, columns, depth


def feature_names(groups, code):
    return [c for k, features in groups.items() if k in code for c in features]


def verify_folds(board, roster, ext, seed):
    path = board/"game_folds.csv"
    require(sha256_file(path) == ext["folds_sha256"], "Fold digest mismatch")
    folds = pd.read_csv(path, index_col="GameID")
    require(folds.partition.equals(roster), "Fold roster mismatch")
    games = sorted(roster.index[roster == "train"])
    np.random.default_rng(seed).shuffle(games)
    expected = pd.Series(-1, index=roster.index)
    expected.loc[games] = np.arange(len(games)) % 3
    require(folds.fold.equals(expected), "Distillation fold drift")


def audit(x, columns, directory, smoke):
    import hashlib
    rows = []
    hashes = {}
    for name, col in zip(columns, x.T, strict=True):
        digest = hashlib.sha256(col.tobytes()).hexdigest()
        valid = col[np.isfinite(col)]
        if not len(valid) and smoke:
            rows.append(dict(column=name, missing=len(col)))
            continue
        require(len(valid), f"Empty training column {name}")
        rows.append(dict(column=name, missing=len(col)-len(valid), minimum=valid.min(),
                         maximum=valid.max(), constant=valid.min() == valid.max(),
                         duplicate_of=hashes.get(digest)))
        hashes[digest] = name
    pd.DataFrame(rows).to_csv(directory/"audit.csv", index=False)
    sample = x[np.random.default_rng(42).choice(len(x), min(20000, len(x)), replace=False)]
    corr = pd.DataFrame(sample, columns=columns).corr(min_periods=100)
    pairs = np.argwhere(np.triu(np.abs(corr.values) >= .995, 1))
    pd.DataFrame([(columns[i], columns[j], corr.iat[i,j]) for i,j in pairs],
                 columns=["a","b","correlation"]).to_csv(directory/"near_duplicates.csv", index=False)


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


def run_suite(directory, launch, config, update):
    smoke = launch["mode"].endswith("-smoke")
    direct = launch["mode"].startswith("direct4")
    deadline = time.monotonic()+launch["benchmark_minutes"]*60
    update(dict(phase="checking_inputs", checkpoint=launch["checkpoint"]))
    reference = Path(launch["reference_run"])
    params = read(reference/"parameters.json")
    for kind, rounds in (("classification",137), ("regression",824)):
        require(params[kind]["n_estimators"] == rounds and params[kind]["n_jobs"] == 12,
                "Baseline settings drift")
        if smoke:
            params[kind].update(n_estimators=2, n_jobs=4)
    (directory/"parameters.json").write_text(json.dumps(params, indent=2))
    x, y, z, n, groups, columns, depth = prepare(directory, launch, config, update, smoke)
    results = []
    full = np.flatnonzero(depth == 7)
    np.save(directory/"full_history_validation_indices.npy", full[full >= n]-n)
    suite = DIRECT if direct else {**{f"E{i:02}": code for i, code in enumerate(PLAN, 1)},
                                   "H08": BOARD, "H16": DYNAMIC}
    for index, (name, code) in enumerate(suite.items(), 1):
        sensitivity = name.startswith("H")
        folder = directory/name
        folder.mkdir()
        # Keep the frozen extraction order even when groups were introduced out of order.
        names = feature_names(groups, code)
        (folder/"features.json").write_text(json.dumps(names))
        data = x[:, [columns.index(c) for c in names]]
        if sensitivity:
            data = data[full]
        cut = int((full < n).sum()) if sensitivity else n
        y_fit, z_fit = (y[full], z[full]) if sensitivity else (y, z)
        predictions = {}
        for kind, model, target in (("classification", lgb.LGBMClassifier, y_fit),
                                    ("regression", lgb.LGBMRegressor, z_fit)):
            def report(env):
                if time.monotonic() > deadline:
                    raise TimeoutError("Stepwise budget exhausted")
                if env.iteration % 20 == 0:
                    update(dict(phase=kind, model=name, features=len(names), groups=code,
                                round=env.iteration+1, total=env.end_iteration))
            update(dict(phase=kind, model=name, features=len(names), groups=code, round=0))
            fitted = model(**params[kind]).fit(data[:cut], target[:cut], feature_name=names,
                                               callbacks=[report])
            path = folder/(kind+".txt")
            fitted.booster_.save_model(str(path))
            restored = lgb.Booster(model_file=str(path))
            require(restored.feature_name() == names, "Reloaded feature order mismatch")
            pred = restored.predict(data[cut:], num_threads=config.runtime.worker_threads)
            np.testing.assert_allclose(pred[:32], fitted.booster_.predict(data[cut:cut+32]))
            predictions[kind] = pred
            del fitted, restored
        p = predictions["classification"]
        estimate = np.clip(np.expm1(predictions["regression"]), 0, 10)
        np.testing.assert_allclose(p.sum(axis=1), 1)
        np.savez(folder/"validation.npz", probabilities=p, cpl=estimate)
        results.append(dict(model=name, groups=code, features=len(names),
                            train_rows=cut, validation_rows=len(p),
                            **metrics(y_fit[cut:], p, np.expm1(z_fit[cut:]), estimate)))
        pd.DataFrame(results).to_csv(directory/"validation.csv", index=False)
        update(dict(phase="validated", model=name, completed=index, total=len(suite)))
        del data
    update(dict(phase="paired_game_bootstrap"))
    bootstrap(directory, y[n:], np.expm1(z[n:]), depth[n:], 10 if smoke else 1000, direct)
    update(dict(phase="suite_complete", comparison=str(directory/"validation.csv")))
    return True


def paired_ap(truth, score, groups, frequencies):
    """Weighted average precision with tied scores pooled at one threshold."""
    order = np.argsort(-score, kind="stable")
    ends = np.flatnonzero(np.r_[np.diff(score[order]) != 0, True])
    ranks = groups[order]
    positive = truth[order]
    result = []
    for weights in frequencies:
        w = weights[ranks]
        total = np.cumsum(w)[ends]
        tp = np.cumsum(w*positive)[ends]
        precision = np.divide(tp, total, out=np.zeros(len(tp)), where=total > 0)
        result.append((precision*np.diff(np.r_[0, tp])).sum()/max(1, tp[-1]))
    return np.asarray(result)


def bootstrap(directory, y, actual, depth, repetitions=1000, direct=False):
    """Paired game resampling, preserving all positions for each sampled game."""
    keys = pd.read_csv(directory/"validation_keys.csv")
    pairs = DIRECT_PAIRS if direct else ("E01 E08", "E08 E16", "E08 E20", "E16 E23", "E20 E23",
             "E16 E30", "E23 E31", "E31 M09", "E01 E09", "H08 H16")
    rows = []
    cache = {}
    for pair in pairs:
        left, right = pair.split()
        mask = depth == 7 if left.startswith("H") else np.ones(len(y), bool)
        groups, ids = pd.factorize(keys.GameID[mask])
        counts = np.bincount(groups)
        draws = np.random.default_rng(42).integers(len(ids), size=(repetitions, len(ids)))
        frequencies = np.vstack([np.ones(len(ids), dtype=int),
                                 *[np.bincount(d, minlength=len(ids)) for d in draws]])
        losses = []
        for model in (left, right):
            path = (directory/"reference_predictions.npz" if model == "M09"
                    else directory/model/"validation.npz")
            with np.load(path) as predictions:
                p, cpl = predictions["probabilities"], predictions["cpl"]
            if model not in cache:
                cache[model] = paired_ap(y[mask] >= 3, p[:, 3:].sum(1), groups, frequencies)
            ll = -np.log(np.clip(p[np.arange(len(p)), y[mask]], 1e-15, 1))
            brier = ((p-np.eye(5)[y[mask]])**2).sum(axis=1)
            losses.append(np.stack([np.bincount(groups, weights=v)
                                    for v in (ll, brier, abs(cpl-actual[mask]))]))
        delta = losses[1]-losses[0]
        ap = cache[right]-cache[left]
        lower, upper = np.quantile(ap[1:], [.025,.975])
        rows.append(dict(baseline=left, candidate=right, metric="blunder_or_worse_ap",
                         games=len(ids), delta=ap[0], lower=lower, upper=upper))
        sizes = counts[draws].sum(axis=1)
        for metric, diff in zip(("log_loss", "brier", "mae"), delta, strict=True):
            lower, upper = np.quantile(diff[draws].sum(axis=1)/sizes, [.025,.975])
            rows.append(dict(baseline=left, candidate=right, metric=metric, games=len(ids),
                             delta=diff.sum()/counts.sum(), lower=lower, upper=upper))
    pd.DataFrame(rows).to_csv(directory/"paired_intervals.csv", index=False)

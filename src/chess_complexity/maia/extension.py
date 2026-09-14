"""Immutable, resumable feature sidecars; the original checkpoint is read-only."""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

import chess
import pandas as pd

from chess_complexity.checkpoints import (
    METADATA_NAME,
    fingerprint,
    load_checkpoint,
    sha256_file,
    source_identity,
)
from chess_complexity.features.clock import CLOCK_FEATURE_COLUMNS, add_clock_features
from chess_complexity.maia.adapter import MaiaAdapter, upstream_pin
from chess_complexity.maia.features import (
    EXTENSION_COLUMNS,
    KEYS,
    Position,
    move_risks,
    summarize,
)
from chess_complexity.modeling.training import SPLIT_COLUMN, load_model_run

VERSION = 1
PILOT_COUNTS = {"train": 200, "calibration": 20, "test": 20}
SOURCE_COLUMNS = ["GameNum", "MoveNumber", "Player", "FEN", "Clock", "TimeControl"]


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def key_digest(frame: pd.DataFrame) -> str:
    if frame.duplicated(KEYS).any() or frame[KEYS].isna().any().any():
        raise ValueError("Duplicate or missing extension row identities.")
    return fingerprint({"keys": frame[KEYS].to_dict("records")})


def split_digest(frame: pd.DataFrame) -> str:
    return fingerprint({"games": frame[["game_id", SPLIT_COLUMN]]
                        .sort_values("game_id").to_dict("records")})


def prepare_reference(checkpoint, config, baseline, outer_split, pilot):
    """Validate the exact reference and retain whole games from its inner partitions."""
    _, _, _, columns, _ = load_model_run(baseline)
    saved = read_json(baseline / "training_config.json")
    metadata = read_json(checkpoint / METADATA_NAME)
    if (saved["model_family"] != "lightgbm" or saved["classification_strategy"] != "multiclass"
            or saved["evaluation_partition"] != "inner_validation" or len(columns) != 318
            or columns != metadata["predictor_columns"]
            or saved["checkpoint"]["sha256"] != metadata["checkpoint_sha256"]
            or saved["identities"]["target"] != fingerprint(asdict(config.targets))):
        raise ValueError("Reference model, target, checkpoint or 318-feature contract differs.")
    outer = pd.read_csv(outer_split)
    inner = pd.read_csv(baseline / "split_game_ids.csv")
    for split in (outer, inner):
        if (list(split.columns) != ["game_id", SPLIT_COLUMN]
                or split.game_id.duplicated().any()
                or not split[SPLIT_COLUMN].isin(["train", "calibration", "test"]).all()):
            raise ValueError("Invalid saved game split.")
    if (split_digest(outer) != saved["identities"]["outer_split"]
            or split_digest(inner) != saved["identities"]["split"]
            or set(inner.game_id) != set(outer.loc[outer[SPLIT_COLUMN] == "train", "game_id"])):
        raise ValueError("Saved inner partition differs or includes outer holdouts.")
    if pilot:
        inner = pd.concat([inner.loc[inner[SPLIT_COLUMN] == name].sort_values("game_id").head(n)
                           for name, n in PILOT_COUNTS.items()], ignore_index=True)
        if inner[SPLIT_COLUMN].value_counts().to_dict() != PILOT_COUNTS:
            raise ValueError("Insufficient complete games for the approved pilot.")
    frame = load_checkpoint(checkpoint, config)
    frame = frame.loc[frame.game_id.isin(inner.game_id)].sort_values(KEYS).reset_index(drop=True)
    if set(frame.game_id) != set(inner.game_id):
        raise ValueError("Checkpoint lacks selected games.")
    key_digest(frame)
    return frame, inner.sort_values("game_id").reset_index(drop=True), saved, metadata


def prepare_standalone(checkpoint, config):
    """Load every immutable checkpoint row without requiring a prior model run.

    This is used when the selected feature checkpoint is a deliberately balanced
    training population.  Maia history still comes only from the separately
    recorded complete-game context source.
    """
    parent = read_json(checkpoint / METADATA_NAME)
    frame = load_checkpoint(checkpoint, config).sort_values(KEYS).reset_index(drop=True)
    key_digest(frame)
    context_path = config.maia_context_csv or config.paths.data_csv
    context_header = pd.read_csv(context_path, nrows=0).columns.tolist()
    context_identity = source_identity(context_path, context_header)
    if parent["extraction"].get("maia_context_source") != context_identity:
        raise ValueError("Configured complete-game Maia context differs from the parent checkpoint.")
    return frame, parent, context_identity


def build_context(frame: pd.DataFrame, source: pd.DataFrame) -> pd.DataFrame:
    """Shift raw rows before reading FEN/clock; current outcomes are inaccessible."""
    raw = source[SOURCE_COLUMNS].copy()
    raw["ply_number"] = raw.MoveNumber * 2 + raw.Player.map({"w": 0, "b": 1})
    raw = raw.sort_values(["GameNum", "ply_number"]).reset_index(drop=True)
    if raw.duplicated(["GameNum", "ply_number"]).any():
        raise ValueError("Source has duplicate game/ply keys.")
    raw = add_clock_features(raw)
    raw["pre_fen"] = raw.groupby("GameNum", sort=False).FEN.shift(1)
    # Only shifted boards are retained. No actual move, label or current post-FEN survives.
    lookup = {}
    for game, group in raw.groupby("GameNum", sort=False):
        history, previous_ply = [], None
        for row in group.itertuples(index=False):
            if previous_ply is not None and row.ply_number != previous_ply + 1:
                raise ValueError("Source history has a missing ply; cannot reconstruct safely.")
            previous_ply = row.ply_number
            if not isinstance(row.pre_fen, str):
                continue
            lookup[(game, row.ply_number)] = {
                "pre_fen": row.pre_fen, "preceding_fens": tuple(history[-7:]),
                **{name: getattr(row, name) for name in CLOCK_FEATURE_COLUMNS},
            }
            history.append(row.pre_fen)
    records = []
    for row in frame[[*KEYS, "pre_fen", "WhiteElo", "BlackElo"]].itertuples(index=False):
        context = lookup.get((row.game_id, row.ply_number))
        if context is None or context["pre_fen"] != row.pre_fen:
            raise ValueError("Source history and parent checkpoint disagree on a position key.")
        white = chess.Board(row.pre_fen).turn
        own, opp = (row.WhiteElo, row.BlackElo) if white else (row.BlackElo, row.WhiteElo)
        Position(row.pre_fen, context["preceding_fens"], float(own), float(opp))
        records.append({"game_id": row.game_id, "ply_number": row.ply_number, **context,
                        "mover_rating": float(own), "opponent_rating": float(opp),
                        "rating_difference": float(own) - float(opp)})
    return pd.DataFrame(records)


def scan_context(frame, config, deadline, progress):
    selected, scanned = [], 0
    games = set(frame.game_id)
    context_source = config.maia_context_csv or config.paths.data_csv
    for chunk in pd.read_csv(context_source, usecols=SOURCE_COLUMNS,
                             chunksize=config.chunk_rows):
        if time.monotonic() >= deadline:
            raise TimeoutError("Deadline during restricted-column source scan.")
        selected.append(chunk.loc[chunk.GameNum.isin(games)])
        scanned += len(chunk)
        progress({"phase": "maia_context_scan", "source_rows_scanned": scanned})
    return build_context(frame, pd.concat(selected, ignore_index=True))


def extraction_settings():
    # Version code independently; changes never invalidate the original extractor.
    root = Path(__file__).parent
    return {"version": VERSION, "columns": EXTENSION_COLUMNS, "history": 8,
            "padding": "upstream repeats earliest available position",
            "source_columns": SOURCE_COLUMNS, "quiet": "neither capture nor check",
            "risk": "max(0, opponent positive SEE, mover hanging value); mate in one = 100",
            "source_files": {name: sha256_file(root / name)
                             for name in ("adapter.py", "features.py", "extension.py")}}


def _save_pickle(path, value):
    temporary = path.with_suffix(path.suffix + ".partial")
    pd.to_pickle(value, temporary)
    temporary.replace(path)


def _load_batch(directory, index, expected_keys):
    receipt_path = directory / f"batch_{index:06d}.json"
    if not receipt_path.exists():
        return None
    receipt = read_json(receipt_path)
    artifact = directory / f"batch_{index:06d}.pkl"
    if sha256_file(artifact) != receipt["sha256"]:
        raise ValueError(f"Corrupt completed Maia batch {index}.")
    value = pd.read_pickle(artifact)
    features = value["features"]
    if (list(features.columns) != KEYS + EXTENSION_COLUMNS
            or key_digest(features) != key_digest(expected_keys)
            or receipt["keys"] != key_digest(features)
            or len(value["moves"]) != len(features)):
        raise ValueError("Completed batch keys, order or schema differs.")
    return value


def _extract_resolved(frame, parent, config, output, weights, identity, *, split=None,
                      batch_size=128, deadline=float("inf"), progress=lambda event: None):
    if batch_size < 1:
        raise ValueError("Batch size must be positive.")
    started = time.monotonic()
    output.mkdir(parents=True, exist_ok=True)
    if (output / "identity.json").exists():
        if read_json(output / "identity.json") != identity:
            raise ValueError("Extension resume identity differs; create a new artifact.")
    else:
        if any(output.iterdir()):
            raise ValueError("New extension directory must be empty.")
        write_json(output / "identity.json", identity)
        if split is not None:
            split.to_csv(output / "split_game_ids.csv", index=False)
    if (output / "completion.json").exists():
        load_extension(output, frame, parent)
        return output
    context_path = output / "context.pkl"
    if (output / "context.json").exists():
        if sha256_file(context_path) != read_json(output / "context.json")["sha256"]:
            raise ValueError("Cached context is corrupt.")
        context = pd.read_pickle(context_path)
    else:
        progress({"phase": "maia_context_start", "total_rows": len(frame)})
        context = scan_context(frame, config, deadline, progress)
        _save_pickle(context_path, context)
        write_json(output / "context.json", {"sha256": sha256_file(context_path)})
    if key_digest(context) != key_digest(frame):
        raise ValueError("Cached context keys differ.")
    adapter = MaiaAdapter(weights, threads=config.runtime.worker_threads)
    if (output / "dependency.json").exists():
        prior = read_json(output / "dependency.json")
        if {k: v for k, v in prior.items() if k != "weights_path"} != {
                k: v for k, v in adapter.provenance.items() if k != "weights_path"}:
            raise ValueError("Runtime dependency differs from cached Maia inference.")
    else:
        write_json(output / "dependency.json", adapter.provenance)
    for index, start in enumerate(range(0, len(context), batch_size)):
        block = context.iloc[start:start + batch_size]
        cached = _load_batch(output, index, block)
        if cached is not None:
            continue
        if time.monotonic() >= deadline:
            raise TimeoutError("Maia extraction deadline; completed batches can be resumed.")
        positions = [Position(row.pre_fen, row.preceding_fens, row.mover_rating, row.opponent_rating)
                     for row in block.itertuples(index=False)]
        stage = time.monotonic()
        policies = adapter.predict(positions)
        inference_seconds = time.monotonic() - stage
        stage = time.monotonic()
        risks = [move_risks(position.fen) for position in positions]
        tactical_seconds = time.monotonic() - stage
        rows, moves = [], []
        for row, position, policy, risk in zip(block.to_dict("records"), positions, policies, risks, strict=True):
            rows.append({**{k: row[k] for k in KEYS}, **summarize(position.fen, policy, risk),
                         **{k: row[k] for k in EXTENSION_COLUMNS if k in row}})
            moves.append({"fen": position.fen, "policy": policy, "risk": risk})
        values = pd.DataFrame(rows, columns=KEYS + EXTENSION_COLUMNS)
        artifact = output / f"batch_{index:06d}.pkl"
        _save_pickle(artifact, {"features": values, "moves": moves})
        write_json(output / f"batch_{index:06d}.json", {
            "sha256": sha256_file(artifact), "keys": key_digest(values), "rows": len(values),
            "maia_inference_seconds": inference_seconds, "tactical_seconds": tactical_seconds})
        event = {"phase": "maia_features", "completed_rows": start + len(block),
                 "total_rows": len(context), "elapsed_seconds": time.monotonic() - started,
                 "batch_inference_seconds": inference_seconds, "batch_tactical_seconds": tactical_seconds}
        write_json(output / "progress.json", event)
        progress(event)
    manifest = {p.name: sha256_file(p) for p in output.iterdir()
                if p.suffix in {".pkl", ".json", ".csv"}
                and p.name not in {"progress.json", "supervision.json"}}
    write_json(output / "completion.json", {"status": "complete", "files": manifest,
                                           "elapsed_seconds": time.monotonic() - started})
    load_extension(output, frame, parent)
    return output


def extract(checkpoint, config, baseline, outer_split, output, weights, *, pilot=True,
            batch_size=128, deadline=float("inf"), progress=lambda event: None):
    frame, split, _saved, parent = prepare_reference(checkpoint, config, baseline, outer_split, pilot)
    identity = {"parent_sha256": parent["checkpoint_sha256"],
                "parent_extraction_fingerprint": parent["extraction_fingerprint"],
                "parent_metadata_sha256": sha256_file(checkpoint / METADATA_NAME),
                "baseline_manifest_sha256": sha256_file(baseline / "artifact_manifest.json"),
                "baseline_run": str(baseline.resolve()), "outer_split": str(outer_split.resolve()),
                "keys": key_digest(frame), "split": split_digest(split), "pilot": pilot,
                "mode": "reference_partition", "settings": extraction_settings(), "upstream": upstream_pin(),
                "batch_size": batch_size, "row_count": len(frame),
                "source": parent["source"], "base_columns": parent["predictor_columns"],
                "date_evidence": {"source_date_columns": [c for c in parent["source"]["columns"]
                                                          if "date" in c.lower()],
                                  "maia_training_period": upstream_pin()["training_period"],
                                  "status": "preliminary", "overlap_excluded": False,
                                  "reason": "No verified game-date range establishes non-overlap."}}
    return _extract_resolved(frame, parent, config, output, weights, identity, split=split,
                             batch_size=batch_size, deadline=deadline, progress=progress)


def extract_standalone(checkpoint, config, output, weights, *, batch_size=128,
                       deadline=float("inf"), progress=lambda event: None):
    """Create a sealed Maia sidecar for every row in a compatible checkpoint."""
    frame, parent, context_identity = prepare_standalone(checkpoint, config)
    identity = {"parent_sha256": parent["checkpoint_sha256"],
                "parent_extraction_fingerprint": parent["extraction_fingerprint"],
                "parent_metadata_sha256": sha256_file(checkpoint / METADATA_NAME),
                "keys": key_digest(frame), "mode": "standalone_checkpoint",
                "settings": extraction_settings(), "upstream": upstream_pin(),
                "batch_size": batch_size, "row_count": len(frame),
                "source": parent["source"], "maia_context_source": context_identity,
                "base_columns": parent["predictor_columns"],
                "date_evidence": {"source_date_columns": [c for c in parent["source"]["columns"]
                                                          if "date" in c.lower()],
                                  "maia_training_period": upstream_pin()["training_period"],
                                  "status": "preliminary", "overlap_excluded": False,
                                  "reason": "No verified game-date range establishes non-overlap."}}
    return _extract_resolved(frame, parent, config, output, weights, identity,
                             batch_size=batch_size, deadline=deadline, progress=progress)


def load_extension(directory, expected, parent, *, subset=False):
    """Validate the entire seal and keys before allowing any subset used by search."""
    seal = read_json(directory / "completion.json")
    if seal["status"] != "complete":
        raise ValueError("Feature extension is incomplete.")
    for name, checksum in seal["files"].items():
        if Path(name).name != name or sha256_file(directory / name) != checksum:
            raise ValueError("Extension seal is corrupt.")
    identity = read_json(directory / "identity.json")
    if (identity["parent_sha256"] != parent["checkpoint_sha256"]
            or identity["parent_extraction_fingerprint"] != parent["extraction_fingerprint"]
            or identity["settings"] != extraction_settings()
            or identity["upstream"] != upstream_pin()):
        raise ValueError("Extension parent, feature definition or upstream revision differs.")
    context = pd.read_pickle(directory / "context.pkl")
    if key_digest(context) != identity["keys"] or len(context) != identity["row_count"]:
        raise ValueError("Extension context does not cover the recorded keys.")
    chunks = []
    for index, start in enumerate(range(0, len(context), identity["batch_size"])):
        block = context.iloc[start:start + identity["batch_size"]]
        cached = _load_batch(directory, index, block)
        if cached is None:
            raise ValueError("Extension has a missing completed batch.")
        chunks.append(cached["features"])
    frame = pd.concat(chunks, ignore_index=True)
    if key_digest(frame) != identity["keys"]:
        raise ValueError("Extension total key coverage differs.")
    if not subset and key_digest(expected) != identity["keys"]:
        raise ValueError("Extension does not cover exactly the requested experiment rows.")
    indexed = frame.set_index(KEYS)
    wanted = pd.MultiIndex.from_frame(expected[KEYS])
    if not wanted.isin(indexed.index).all():
        raise ValueError("Extension lacks requested rows; unmatched rows cannot be dropped.")
    selected = indexed.loc[wanted].reset_index()
    if list(selected.columns) != KEYS + EXTENSION_COLUMNS:
        raise ValueError("Extension ordered columns differ.")
    return selected


def join_extension(base, extension):
    if any(c in base for c in EXTENSION_COLUMNS) or key_digest(base) != key_digest(extension):
        raise ValueError("Extension join requires identical ordered keys and new columns.")
    joined = pd.concat([base.reset_index(drop=True), extension[EXTENSION_COLUMNS].reset_index(drop=True)], axis=1)
    pd.testing.assert_frame_equal(base.reset_index(drop=True), joined[base.columns], check_exact=True)
    return joined

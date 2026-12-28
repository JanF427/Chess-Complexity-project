"""Immutable feature-checkpoint creation, loading, and compatibility checks."""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from chess_complexity.config import ProjectConfig, validate_checkpoint_filename
from chess_complexity.data.pipeline import load_game_sample, reconstruct_pre_move_positions
from chess_complexity.features.clock import CLOCK_FEATURE_COLUMNS
from chess_complexity.features.eval import (
    _eval_columns,
    _eval_depth_columns,
    eval_feature_columns,
    extract_eval_features,
)
from chess_complexity.features.fen import extract_fen_features, fen_feature_group_columns
from chess_complexity.progress import PhaseProgress, ProgressCallback

GROUP_ORDER = ("fen", "clock", "eval", "ratings", "maia", "maia_stockfish", "omitted")
CHECKPOINT_VERSION = 2
METADATA_NAME = "checkpoint_metadata.json"
MANIFEST_NAME = "feature_group_manifest.json"
PREDICTOR_COLUMNS_NAME = "feature_columns.csv"


class CheckpointCompatibilityError(ValueError):
    """Raised when a checkpoint cannot be safely reused."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_identity(path: Path, schema: list[str]) -> dict[str, Any]:
    stat = path.stat()
    digest = sha256_file(path)
    after = path.stat()
    if (stat.st_size, stat.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise CheckpointCompatibilityError("Source changed while hashing.")
    return {
        "path": str(path.resolve()),
        "sha256": digest,
        "size_bytes": stat.st_size,
        "modified_ns": stat.st_mtime_ns,
        "columns": schema,
    }


def extractor_identity() -> dict[str, Any]:
    from importlib.metadata import version
    root = Path(__file__).parent
    files = [Path(__file__), root / "data" / "pipeline.py", *sorted((root / "features").glob("*.py"))]
    return {
        "files": {p.relative_to(root).as_posix(): sha256_file(p) for p in files},
        "libraries": {name: version(name) for name in ("numpy", "pandas", "python-chess", "chess")},
    }


def compatible_extractor(recorded: dict, *, scored: bool) -> bool:
    current = extractor_identity()
    if recorded == current:
        return True
    # The previously shipped v2 move extractor (LF and CRLF) has identical
    # legacy semantics. Still require every other file and library to match.
    if scored or not isinstance(recorded, dict) or not isinstance(recorded.get("files"), dict):
        return False
    old = recorded["files"].get("checkpoints.py")
    if old not in (
        "5f68d6a063e1dee3f8edb07e13b250f11996a8c92217aecac69d70cd9e4f7213",
        "2e25b7e5a18d8f0ea1fa5f07d24f67acfc2a584bf850553c1e455b15aafdd553",
    ):
        return False
    return recorded == {**current, "files": {**current["files"], "checkpoints.py": old}}


def scored_identity() -> dict:
    root = Path(__file__).parent
    return {name: sha256_file(root / name) for name in (
        "data/scored.py", "maia/scored.py", "maia/features.py",
    )}


def effective_extraction_config(
    config: ProjectConfig, *, games: int | None = None, random_sample: bool | None = None
) -> dict[str, Any]:
    settings = {
        "checkpoint_version": CHECKPOINT_VERSION,
        "maia_context_source": (
            source_identity(config.maia_context_csv, pd.read_csv(config.maia_context_csv, nrows=0).columns.tolist())
            if config.maia_context_csv is not None else None
        ),
        "extractor": extractor_identity(),
        "sample_games": config.sample_games if games is None else games,
        "sample_games_randomly": config.sample_games_randomly if random_sample is None else random_sample,
        "game_pool_random_seed": config.game_pool_random_seed,
        "use_fen": config.features.use_fen,
        "fen_feature_groups": list(config.features.fen_feature_groups),
        "use_clock": config.features.use_clock,
        "use_eval_stats": config.features.use_eval_stats,
        "eval_top_j": config.features.eval_top_j,
        "eval_mate_pawns": config.features.eval_mate_pawns,
        "forced_line_gap_pawns": config.features.forced_line_gap_pawns,
    }
    if config.source_format == "maia_stockfish":
        settings.update(
            source_format=config.source_format,
            scored_files=scored_identity(),
            scored_features=asdict(config.features),
            scored_bands=[
                {"name": band.name, "minimum": band.minimum, "maximum": band.maximum}
                for band in config.targets.bands
            ] if config.features.use_maia_stockfish else [],
            source_test_games=config.split.test_games,
            source_total_games=config.split.total_games,
        )
    return settings


def fingerprint(value: dict[str, Any]) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _fen_record(args: tuple[str, dict[str, bool]]) -> dict[str, float]:
    fen, enabled = args
    return extract_fen_features(fen, enabled)


def _fen_batch(fens: list[str], enabled: dict[str, bool], columns: list[str]) -> np.ndarray:
    return np.asarray([
        [record[column] for column in columns]
        for record in (extract_fen_features(fen, enabled) for fen in fens)
    ], dtype=float)


def extract_fen_matrix(
    fens: list[str], enabled: dict[str, bool], columns: list[str], workers: int,
    progress: ProgressCallback | None = None,
) -> np.ndarray:
    """Bound queued work and report completed batches without changing feature/row order."""
    matrix = np.empty((len(fens), len(columns)), dtype=float)
    tracker = PhaseProgress(progress, "extract_fen_features", len(fens))
    batch_size = 32
    if workers == 1:
        for start in range(0, len(fens), batch_size):
            chunk = _fen_batch(fens[start:start + batch_size], enabled, columns)
            matrix[start:start + len(chunk)] = chunk
            tracker.update(start + len(chunk))
        return matrix
    # Avoid submitting millions of tasks or accumulating per-row dictionaries in the parent.
    # At most two batches per worker are outstanding; completed batches fill their exact rows.
    with ProcessPoolExecutor(max_workers=workers) as executor:
        pending = {}
        next_row = completed = 0
        while next_row < len(fens) or pending:
            while next_row < len(fens) and len(pending) < workers * 2:
                start = next_row
                next_row += batch_size
                pending[executor.submit(
                    _fen_batch, fens[start:next_row], enabled, columns,
                )] = start
            done, _ = wait(pending, timeout=10, return_when=FIRST_COMPLETED)
            for future in done:
                start = pending.pop(future)
                chunk = future.result()
                matrix[start:start + len(chunk)] = chunk
                completed += len(chunk)
            tracker.update(completed, worker_processes=workers, queued_batches=len(pending))
    return matrix


def extract_frame(
    config: ProjectConfig, *, games: int | None = None, random_sample: bool | None = None,
    progress: ProgressCallback | None = None,
) -> tuple[pd.DataFrame, dict[str, list[str]], dict[str, Any]]:
    effective = effective_extraction_config(config, games=games, random_sample=random_sample)
    source = config.paths.data_csv
    scored = config.source_format == "maia_stockfish"
    extra_groups, details = {}, {}
    if scored:
        from chess_complexity.data.scored import add_ratings, load_scored

        raw, extra_groups, details = load_scored(
            config, effective["sample_games"], effective["sample_games_randomly"], progress,
        )
    else:
        raw = load_game_sample(
            source, games=effective["sample_games"], random_sample=effective["sample_games_randomly"],
            seed=config.game_pool_random_seed, chunk_rows=config.chunk_rows, progress=progress,
        )
    frame, summary = reconstruct_pre_move_positions(
        raw, progress=progress, use_clock=config.features.use_clock,
    )
    del raw
    enabled = {name: True for name in config.features.fen_feature_groups}
    manifest: dict[str, list[str]] = {"fen": []}
    if config.features.use_fen:
        feature_groups = fen_feature_group_columns(config.features.fen_feature_groups)
        manifest["fen"] = [column for columns in feature_groups.values() for column in columns]
        matrix = extract_fen_matrix(
            frame["pre_fen"].tolist(), enabled, manifest["fen"],
            config.runtime.worker_threads, progress,
        )
        frame = pd.concat([frame, pd.DataFrame(matrix, columns=manifest["fen"])], axis=1)
        del matrix
    if config.features.use_clock:
        manifest["clock"] = list(CLOCK_FEATURE_COLUMNS)
    else:
        manifest["clock"] = []
    if scored:
        if config.features.use_ratings:
            add_ratings(frame)
        manifest.update(extra_groups)
    elif config.features.use_eval_stats:
        eval_cols, depth_cols = _eval_columns(frame), _eval_depth_columns(frame)
        records = [
            extract_eval_features(
                row, eval_cols, depth_cols,
                {name: True for name in ("best_eval", "eval_mean", "best_second_gap", "avg_top_j_gap", "eval_range", "mate_distance", "forced_line", "max_depth_eval_swing")},
                config.features.eval_mate_pawns, config.features.eval_top_j,
                config.features.forced_line_gap_pawns,
            )
            for _, row in frame.iterrows()
        ]
        frame = pd.concat([frame, pd.DataFrame(records)], axis=1)
        manifest["eval"] = eval_feature_columns(
            {name: True for name in ("best_eval", "eval_mean", "best_second_gap", "avg_top_j_gap", "eval_range", "mate_distance", "forced_line", "max_depth_eval_swing")},
            config.features.eval_top_j,
        )
    else:
        manifest["eval"] = []
    frame = frame.rename(columns={"GameNum": "game_id", "GameID": "source_game_id", "MoveNumber": "full_move", "CPL": "raw_cpl"})
    details.update(rows=len(frame), games=summary.games, dropped_first_rows=summary.dropped_first_rows)
    return frame, manifest, details


def predictor_columns(manifest: dict[str, list[str]]) -> list[str]:
    if (not isinstance(manifest, dict) or set(manifest) - set(GROUP_ORDER)
            or not {"fen", "clock", "eval"} <= set(manifest)
            or any(not isinstance(group, list) or not all(isinstance(c, str) for c in group)
                   for group in manifest.values())):
        raise CheckpointCompatibilityError("Invalid checkpoint feature groups.")
    return [name for key in GROUP_ORDER for name in manifest.get(key, [])]


def validate_scored_manifest(manifest: dict, extraction: dict) -> None:
    """Ensure every scored predictor, including its position, follows the saved definitions."""
    from chess_complexity.data.scored import extraction_settings
    from chess_complexity.maia.features import RATING_COLUMNS
    from chess_complexity.maia.scored import feature_groups

    try:
        settings = extraction_settings(extraction)
        features = settings.features
        fen = fen_feature_group_columns(features.fen_feature_groups) if features.use_fen else {}
        expected = {
            "fen": [column for group in fen.values() for column in group],
            "clock": list(CLOCK_FEATURE_COLUMNS) if features.use_clock else [],
            "ratings": list(RATING_COLUMNS) if features.use_ratings else [],
            **feature_groups(settings),
        }
    except (KeyError, TypeError, AttributeError) as exc:
        raise CheckpointCompatibilityError("Incomplete scored extraction settings.") from exc
    if manifest != expected:
        raise CheckpointCompatibilityError("Scored feature groups disagree with extraction settings.")


def create_checkpoint(
    config: ProjectConfig, *, games: int | None = None, random_sample: bool | None = None,
    progress: ProgressCallback | None = None,
) -> Path:
    """Extract a new immutable checkpoint directory and return its path."""

    validate_checkpoint_filename(config.features.checkpoint_filename)
    schema = pd.read_csv(config.paths.data_csv, nrows=0).columns.tolist()
    if progress:
        progress({"phase": "hash_source", "bytes": config.paths.data_csv.stat().st_size})
    identity = source_identity(config.paths.data_csv, schema)
    effective = effective_extraction_config(config, games=games, random_sample=random_sample)
    frame, manifest, details = extract_frame(
        config, games=games, random_sample=random_sample, progress=progress,
    )
    stat = config.paths.data_csv.stat()
    if (stat.st_size, stat.st_mtime_ns) != (identity["size_bytes"], identity["modified_ns"]):
        raise CheckpointCompatibilityError("Source changed during extraction.")
    if effective != effective_extraction_config(config, games=games, random_sample=random_sample):
        raise CheckpointCompatibilityError("Extractor changed during extraction.")
    root = config.paths.model_runs_dir
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%SZ")
    final = root / f"{stamp}__feature_checkpoint"
    index = 2
    while final.exists():
        final = root / f"{stamp}__feature_checkpoint_{index}"
        index += 1
    temp = Path(tempfile.mkdtemp(prefix=".checkpoint-", dir=root))
    try:
        if progress:
            progress({"phase": "write_checkpoint", "rows": len(frame)})
        checkpoint = temp / config.features.checkpoint_filename
        frame.to_pickle(checkpoint)
        predictors = predictor_columns(manifest)
        pd.DataFrame({"column": predictors}).to_csv(temp / PREDICTOR_COLUMNS_NAME, index=False)
        (temp / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        metadata = {
            "checkpoint_version": CHECKPOINT_VERSION,
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "checkpoint_file": checkpoint.name,
            "checkpoint_sha256": sha256_file(checkpoint),
            "source": identity,
            "extraction": effective,
            "extraction_fingerprint": fingerprint(effective),
            "predictor_columns": predictors,
            "frame_columns": frame.columns.tolist(),
            "details": details,
            "runtime": {"worker_processes": config.runtime.worker_threads},
        }
        (temp / METADATA_NAME).write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        temp.replace(final)
        if progress:
            progress({"phase": "checkpoint_complete", "checkpoint": str(final), **details})
    except Exception:
        shutil.rmtree(temp, ignore_errors=True)
        raise
    return final


def _mismatches(metadata: dict[str, Any], config: ProjectConfig, games: int | None, random_sample: bool | None) -> list[str]:
    expected = effective_extraction_config(config, games=games, random_sample=random_sample)
    previous = metadata.get("extraction", {}).get("extractor")
    if previous != expected["extractor"] and compatible_extractor(
        previous, scored=config.source_format == "maia_stockfish",
    ):
        expected["extractor"] = previous
    mismatches: list[str] = []
    if metadata.get("checkpoint_version") != CHECKPOINT_VERSION:
        mismatches.append("checkpoint version")
    if metadata.get("extraction_fingerprint") != fingerprint(expected):
        mismatches.append("extraction configuration")
    elif config.source_format == "maia_stockfish" and fingerprint(metadata.get("extraction")) != fingerprint(expected):
        mismatches.append("scored extraction metadata")
    schema = pd.read_csv(config.paths.data_csv, nrows=0).columns.tolist()
    if metadata.get("source") != source_identity(config.paths.data_csv, schema):
        mismatches.append("source identity")
    return mismatches


def load_checkpoint(
    directory: Path,
    config: ProjectConfig,
    *,
    games: int | None = None,
    random_sample: bool | None = None,
) -> pd.DataFrame:
    directory = directory.resolve()
    metadata_file = directory / METADATA_NAME
    if not metadata_file.is_file():
        raise CheckpointCompatibilityError(f"Checkpoint metadata is missing: {metadata_file}")
    metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    mismatches = _mismatches(metadata, config, games, random_sample)
    if mismatches:
        raise CheckpointCompatibilityError("Incompatible checkpoint: " + ", ".join(mismatches))
    checkpoint = directory / str(metadata.get("checkpoint_file", ""))
    validate_checkpoint_filename(str(metadata.get("checkpoint_file", "")))
    if not checkpoint.is_file() or sha256_file(checkpoint) != metadata.get("checkpoint_sha256"):
        raise CheckpointCompatibilityError("Checkpoint artifact is missing or corrupt.")
    frame = pd.read_pickle(checkpoint)
    predictors = metadata.get("predictor_columns", [])
    if config.source_format == "maia_stockfish":
        manifest = json.loads((directory / MANIFEST_NAME).read_text(encoding="utf-8"))
        validate_scored_manifest(manifest, metadata["extraction"])
        if predictors != predictor_columns(manifest):
            raise CheckpointCompatibilityError("Scored predictor order disagrees with extraction settings.")
    if frame.columns.tolist() != metadata.get("frame_columns") or any(column not in frame for column in predictors):
        raise CheckpointCompatibilityError("Checkpoint column manifest does not match its artifact.")
    forbidden = {"log_cpl", "mistake_category", "preassigned_data_split"}
    if forbidden & set(frame.columns):
        raise CheckpointCompatibilityError("Checkpoint contains M1-T03 target or split fields.")
    return frame

"""Sealed Stockfish consequences for a cached Maia legal-move policy.

The observed move, its CPL, and its post-move evaluation are deliberately absent
from this module.  Every legal move is searched from the same pre-move board.
"""

from __future__ import annotations

import json
import math
import os
import platform
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import chess
import chess.engine
import numpy as np
import pandas as pd

from chess_complexity.checkpoints import sha256_file
from chess_complexity.maia.extension import KEYS, key_digest, read_json, write_json


BAND_COLUMNS = tuple(f"maia_sf_probability_{name}" for name in (
    "accurate", "inaccuracy", "mistake", "blunder", "severe_blunder",
))
VERSION = 1


def _json_default(value: Any):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def _uci_probe(engine: Path) -> dict[str, Any]:
    """Prove that the official universal executable starts and selects its own ISA."""
    if not engine.is_file():
        raise ValueError(f"Stockfish executable does not exist: {engine}")
    result = subprocess.run([str(engine)], input="uci\nisready\nquit\n", text=True,
                            capture_output=True, timeout=15, check=True)
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    name = next((line[8:] for line in lines if line.startswith("id name ")), "")
    if not name.startswith("Stockfish 19"):
        raise ValueError(f"Expected Stockfish 19, received {name or 'no UCI banner'}.")
    lowered = engine.name.lower()
    if "universal" not in lowered:
        raise ValueError("This workflow requires the official Stockfish 19 universal x86-64 executable.")
    return {"path": str(engine.resolve()), "sha256": sha256_file(engine), "uci_name": name,
            "uci_output": lines, "build": "universal-x86-64", "platform": platform.platform(),
            "logical_cpus": os.cpu_count()}


def engine_provenance(engine: Path, *, hash_mb: int, threads: int, nodes: int) -> dict[str, Any]:
    if hash_mb <= 0 or threads != 1 or nodes <= 0:
        raise ValueError("Stockfish requires a positive hash/node budget and exactly one thread per worker.")
    return {**_uci_probe(engine), "hash_mb": hash_mb, "threads_per_engine": threads,
            "node_budget": nodes, "score_pawns_for_mate": 50.0}


def _band(loss: float, bands: list[dict[str, Any]]) -> int:
    matches = [index for index, item in enumerate(bands)
               if ((item.get("minimum") is None or loss >= item["minimum"])
                   and (item.get("maximum") is None or loss < item["maximum"]))]
    if len(matches) != 1:
        raise ValueError(f"Loss {loss} does not match exactly one configured CPL band.")
    return matches[0]


def evaluate_position(fen: str, policy: dict[str, float], *, engine_path: Path,
                      nodes: int, hash_mb: int, bands: list[dict[str, Any]]) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Evaluate every legal move and return Maia probability mass by loss band."""
    board = chess.Board(fen)
    legal = sorted(move.uci() for move in board.legal_moves)
    if sorted(policy) != legal or not np.isclose(sum(policy.values()), 1.0, atol=1e-6):
        raise ValueError("Cached Maia policy must cover every legal move and sum to one.")
    mover = board.turn
    records: list[dict[str, Any]] = []
    with chess.engine.SimpleEngine.popen_uci(str(engine_path)) as engine:
        engine.configure({"Threads": 1, "Hash": hash_mb})
        for uci in legal:
            move = chess.Move.from_uci(uci)
            info = engine.analyse(board, chess.engine.Limit(nodes=nodes), root_moves=[move])
            score = info["score"].pov(mover).score(mate_score=5000)
            if score is None:
                raise ValueError(f"Stockfish produced no numeric score for {uci}.")
            records.append({"uci": uci, "maia_probability": float(policy[uci]),
                            "score_pawns": float(score) / 100.0,
                            "nodes": int(info.get("nodes", 0)), "depth": int(info.get("depth", 0)),
                            "seldepth": int(info.get("seldepth", 0)), "time_seconds": float(info.get("time", 0.0))})
    best = max(item["score_pawns"] for item in records)
    mass = np.zeros(len(bands), dtype=float)
    for item in records:
        item["loss_pawns"] = max(0.0, best - item["score_pawns"])
        item["band_index"] = _band(item["loss_pawns"], bands)
        item["band"] = bands[item["band_index"]]["name"]
        mass[item["band_index"]] += item["maia_probability"]
    if not np.isclose(mass.sum(), 1.0, atol=1e-6):
        raise ValueError("Complete legal-move probability mass did not sum to one.")
    return dict(zip(BAND_COLUMNS, map(float, mass), strict=True)), records


def _atomic_pickle(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    pd.to_pickle(value, temporary)
    temporary.replace(path)


def _load_batch(directory: Path, index: int, expected: pd.DataFrame) -> dict[str, Any] | None:
    receipt = directory / f"batch_{index:06d}.json"
    if not receipt.exists():
        return None
    value = pd.read_pickle(directory / f"batch_{index:06d}.pkl")
    meta = read_json(receipt)
    if sha256_file(directory / f"batch_{index:06d}.pkl") != meta["sha256"]:
        raise ValueError("Stockfish batch checksum differs.")
    if list(value["features"].columns) != KEYS + list(BAND_COLUMNS) or key_digest(value["features"]) != key_digest(expected):
        raise ValueError("Stockfish batch keys or feature schema differs.")
    return value


def extract(maia_extension: Path, output: Path, engine_path: Path, bands: list[dict[str, Any]], *,
            nodes: int = 100_000, workers: int = 12, hash_mb: int = 256, pilot_positions: int | None = 50,
            seed: int = 42, deadline: float = math.inf, progress=lambda event: None) -> Path:
    """Create/resume a sealed engine sidecar from a completed Maia extension."""
    if workers < 1 or pilot_positions is not None and pilot_positions < 1:
        raise ValueError("Workers and pilot positions must be positive.")
    identity_maia = read_json(maia_extension / "identity.json")
    completion = read_json(maia_extension / "completion.json")
    if completion.get("status") != "complete":
        raise ValueError("Maia extension must be complete before Stockfish extraction.")
    context = pd.read_pickle(maia_extension / "context.pkl").reset_index(names="_maia_row")
    split = pd.read_csv(maia_extension / "split_game_ids.csv")
    clock = pd.to_numeric(context["own_pre_move_clock_seconds"], errors="coerce")
    selected = context.loc[clock.ge(30)].merge(split, on="game_id", how="inner", validate="many_to_one")
    if pilot_positions is not None:
        selected = selected.loc[selected.preassigned_data_split.eq("train")]
        selected = selected.iloc[np.random.default_rng(seed).permutation(len(selected))[:pilot_positions]]
    selected = selected.sort_values(KEYS).reset_index(drop=True)
    if selected.empty:
        raise ValueError("No known pre-move clocks of at least 30 seconds were eligible.")
    batch_size = int(identity_maia["batch_size"])
    policies: dict[tuple[int, int], dict[str, float]] = {}
    for batch_index, group in selected.groupby(selected["_maia_row"] // batch_size, sort=True):
        cached = pd.read_pickle(maia_extension / f"batch_{int(batch_index):06d}.pkl")
        for _, row in group.iterrows():
            offset = int(row["_maia_row"]) % batch_size
            keys = tuple(cached["features"].iloc[offset][KEYS])
            if keys != (row["game_id"], row["ply_number"]):
                raise ValueError("Maia policy cache no longer aligns with its context rows.")
            policies[keys] = cached["moves"][offset]["policy"]
    provenance = engine_provenance(engine_path, hash_mb=hash_mb, threads=1, nodes=nodes)
    identity = {"version": VERSION, "maia_extension": str(maia_extension.resolve()),
                "maia_seal_sha256": sha256_file(maia_extension / "completion.json"),
                "maia_identity": identity_maia, "engine": provenance, "bands": bands,
                "clock_filter": {"minimum_pre_move_seconds": 30, "missing": "excluded"},
                "pilot_positions": pilot_positions, "seed": seed, "keys": key_digest(selected),
                "row_count": len(selected), "workers": workers}
    output.mkdir(parents=True, exist_ok=True)
    if (output / "identity.json").exists():
        if read_json(output / "identity.json") != identity:
            raise ValueError("Stockfish sidecar resume identity differs; use a new output directory.")
    elif any(output.iterdir()):
        raise ValueError("A new Stockfish sidecar directory must be empty.")
    else:
        write_json(output / "identity.json", identity)
        selected[KEYS + ["preassigned_data_split"]].to_csv(output / "selected_positions.csv", index=False)
    if (output / "completion.json").exists():
        load_extension(output, selected[KEYS])
        return output
    started = time.monotonic()
    pending = [index for index in range(len(selected))
               if _load_batch(output, index, selected.iloc[[index]][KEYS]) is None]

    def work(index: int):
        row = selected.iloc[index]
        policy = policies.get((int(row.game_id), int(row.ply_number)))
        if policy is None:
            raise ValueError("Maia extension has no policy for selected game/ply.")
        return index, evaluate_position(row.pre_fen, policy, engine_path=engine_path,
                                        nodes=nodes, hash_mb=hash_mb, bands=bands)

    complete = len(selected) - len(pending)
    for offset in range(0, len(pending), workers):
        if time.monotonic() >= deadline:
            raise TimeoutError("Stockfish sidecar deadline reached; completed position batches can resume.")
        group = pending[offset:offset + workers]
        with ThreadPoolExecutor(max_workers=len(group), thread_name_prefix="stockfish") as pool:
            futures = [pool.submit(work, index) for index in group]
            for future in as_completed(futures):
                index, (features, candidates) = future.result()
                row = selected.iloc[index]
                values = pd.DataFrame([{**row[KEYS].to_dict(), **features}], columns=KEYS + list(BAND_COLUMNS))
                artifact = output / f"batch_{index:06d}.pkl"
                _atomic_pickle(artifact, {"features": values, "candidates": candidates})
                write_json(output / f"batch_{index:06d}.json", {"sha256": sha256_file(artifact),
                           "keys": key_digest(values), "rows": 1, "candidate_count": len(candidates)})
                complete += 1
                event = {"phase": "maia_stockfish_features", "completed_rows": complete,
                         "total_rows": len(selected), "elapsed_seconds": time.monotonic() - started}
                write_json(output / "progress.json", event)
                progress(event)
    files = {path.name: sha256_file(path) for path in output.iterdir() if path.suffix in {".json", ".pkl", ".csv"} and path.name not in {"progress.json", "supervision.json", "pilot_report.json", "completion.json"}}
    write_json(output / "completion.json", {"status": "complete", "files": files,
               "elapsed_seconds": time.monotonic() - started})
    return output


def load_extension(directory: Path, expected: pd.DataFrame | None = None) -> pd.DataFrame:
    seal = read_json(directory / "completion.json")
    if seal.get("status") != "complete":
        raise ValueError("Stockfish sidecar is incomplete.")
    for name, digest in seal["files"].items():
        if Path(name).name != name or sha256_file(directory / name) != digest:
            raise ValueError("Stockfish sidecar seal is corrupt.")
    identity = read_json(directory / "identity.json")
    rows = []
    for index in range(identity["row_count"]):
        cached = _load_batch(directory, index, pd.read_csv(directory / "selected_positions.csv").iloc[[index]][KEYS])
        if cached is None:
            raise ValueError("Stockfish sidecar has a missing batch.")
        rows.append(cached["features"])
    frame = pd.concat(rows, ignore_index=True)
    if key_digest(frame) != identity["keys"]:
        raise ValueError("Stockfish sidecar key coverage differs.")
    if expected is not None and key_digest(expected) != key_digest(frame):
        raise ValueError("Stockfish sidecar does not cover the requested rows exactly.")
    return frame


def pilot(maia_extension: Path, output: Path, engine_path: Path, bands: list[dict[str, Any]], *,
          nodes: int = 100_000, stability_nodes: int = 500_000, workers: int = 12,
          hash_mb: int = 256, positions: int = 50, seed: int = 42, deadline: float = math.inf,
          progress=lambda event: None) -> Path:
    """Run the approved 50-position pilot plus a 10-position search-stability check."""
    extract(maia_extension, output, engine_path, bands, nodes=nodes, workers=workers, hash_mb=hash_mb,
            pilot_positions=positions, seed=seed, deadline=deadline, progress=progress)
    stability = output / f"stability_{stability_nodes}_nodes"
    extract(maia_extension, stability, engine_path, bands, nodes=stability_nodes, workers=workers,
            hash_mb=hash_mb, pilot_positions=min(10, positions), seed=seed, deadline=deadline, progress=progress)
    low = load_extension(output)
    high = load_extension(stability)
    joined = low.merge(high, on=KEYS, suffixes=("_low", "_high"), validate="one_to_one")
    delta = np.abs(joined[[f"{name}_low" for name in BAND_COLUMNS]].to_numpy()
                   - joined[[f"{name}_high" for name in BAND_COLUMNS]].to_numpy())
    candidate_rows = []
    for index in range(len(low)):
        candidate_rows.extend(pd.read_pickle(output / f"batch_{index:06d}.pkl")["candidates"])
    candidates = pd.DataFrame(candidate_rows)
    eligible = pd.read_pickle(maia_extension / "context.pkl")
    eligible_positions = int(pd.to_numeric(eligible["own_pre_move_clock_seconds"], errors="coerce").ge(30).sum())
    pilot_seconds = read_json(output / "completion.json")["elapsed_seconds"]
    report = {"status": "complete", "positions": len(low), "stability_positions": len(high),
              "nodes": {"pilot": nodes, "stability": stability_nodes},
              "mean_absolute_band_probability_drift": float(delta.mean()),
              "maximum_absolute_band_probability_drift": float(delta.max()),
              "pilot_seconds": pilot_seconds,
              "stability_seconds": read_json(stability / "completion.json")["elapsed_seconds"],
              "candidate_moves": int(len(candidates)), "median_depth": float(candidates.depth.median()),
              "mate_score_candidates": int(candidates.score_pawns.abs().ge(50).sum()),
              "eligible_positions": eligible_positions,
              "projected_full_seconds_at_pilot_rate": float(pilot_seconds * eligible_positions / len(low))}
    write_json(output / "pilot_report.json", report)
    return output


def join_extension(base: pd.DataFrame, extension: pd.DataFrame) -> pd.DataFrame:
    if any(column in base for column in BAND_COLUMNS) or key_digest(base) != key_digest(extension):
        raise ValueError("Stockfish extension join requires identical ordered keys and new columns.")
    return pd.concat([base.reset_index(drop=True), extension[list(BAND_COLUMNS)].reset_index(drop=True)], axis=1)

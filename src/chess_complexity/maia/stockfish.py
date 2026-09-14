"""Sealed Stockfish consequences for a cached Maia legal-move policy.

The observed move, its CPL, and its post-move evaluation are deliberately absent
from this module. Candidate selection uses only the cached pre-move Maia policy.
"""

from __future__ import annotations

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
VERSION = 2
DEFAULT_NODES = 500_000
DEFAULT_POLICY_MASS = 0.95


def select_moves(board: chess.Board, policy: dict[str, float],
                 policy_mass: float = DEFAULT_POLICY_MASS) -> list[str]:
    """Smallest descending-probability prefix; UCI breaks ties reproducibly."""
    if not math.isfinite(policy_mass) or not 0 < policy_mass <= 1:
        raise ValueError("Policy mass must be finite and in (0, 1].")
    legal = sorted(move.uci() for move in board.legal_moves)
    values = np.asarray(list(policy.values()), dtype=float)
    if (not legal or sorted(policy) != legal or not np.isfinite(values).all()
            or (values < 0).any() or (values > 1).any()
            or not np.isclose(values.sum(), 1.0, atol=1e-6, rtol=0)):
        raise ValueError("Cached Maia policy must cover every legal move with finite nonnegative probabilities and sum to one.")
    ranked = sorted(legal, key=lambda uci: (-policy[uci], uci))
    if policy_mass == 1:
        return ranked  # Explicit all-move reference includes zero-probability moves.
    cumulative = np.cumsum([policy[uci] for uci in ranked]) / math.fsum(policy.values())
    count = min(len(ranked), int(np.searchsorted(cumulative, policy_mass - 1e-12)) + 1)
    return ranked[:count]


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
                      nodes: int, hash_mb: int, bands: list[dict[str, Any]],
                      policy_mass: float = DEFAULT_POLICY_MASS,
                      deadline: float = math.inf) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Return quality probabilities conditional on the selected Maia move set."""
    board = chess.Board(fen)
    legal = select_moves(board, policy, policy_mass)
    if nodes <= 0 or hash_mb <= 0:
        raise ValueError("Stockfish nodes and hash size must be positive.")
    if tuple(f"maia_sf_probability_{band['name']}" for band in bands) != BAND_COLUMNS:
        raise ValueError("Expected the five configured CPL bands in feature order.")
    selected_mass = math.fsum(policy[uci] for uci in legal)
    mover = board.turn
    records: list[dict[str, Any]] = []
    with chess.engine.SimpleEngine.popen_uci(str(engine_path)) as engine:
        engine.configure({"Threads": 1, "Hash": hash_mb})
        for uci in legal:
            if time.monotonic() >= deadline:
                raise TimeoutError("Stockfish deadline reached between candidates.")
            child = board.copy(stack=False)
            child.push_uci(uci)
            # A fresh game token clears search state: scores do not depend on move order.
            info = engine.analyse(child, chess.engine.Limit(nodes=nodes), game=object())
            pov = info["score"].pov(mover)
            # Match parse_eval_pawns: mates map to a fixed magnitude, without distance.
            score = (5000 if pov > chess.engine.Cp(0) else -5000) if pov.is_mate() else pov.score()
            if score is None:
                raise ValueError(f"Stockfish produced no numeric score for {uci}.")
            records.append({"uci": uci, "maia_probability": float(policy[uci]),
                            "conditional_probability": float(policy[uci] / selected_mass),
                            "score_centipawns": int(score),
                            "score_pawns": float(score) / 100.0,
                            "is_mate": pov.is_mate(),
                            "nodes": int(info.get("nodes", 0)), "depth": int(info.get("depth", 0)),
                            "seldepth": int(info.get("seldepth", 0)), "time_seconds": float(info.get("time", 0.0))})
    best = max(item["score_centipawns"] for item in records)
    mass = np.zeros(len(bands), dtype=float)
    for item in records:
        # Subtract integers before conversion so 780 - 750 is exactly the .3 band edge.
        item["loss_pawns"] = max(0, best - item["score_centipawns"]) / 100.0
        item["band_index"] = _band(item["loss_pawns"], bands)
        item["band"] = bands[item["band_index"]]["name"]
        mass[item["band_index"]] += item["conditional_probability"]
    if not np.isclose(mass.sum(), 1.0, atol=1e-6):
        raise ValueError("Conditional selected-move probabilities did not sum to one.")
    return dict(zip(BAND_COLUMNS, map(float, mass), strict=True)), records


def _atomic_pickle(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    pd.to_pickle(value, temporary)
    temporary.replace(path)


def _load_batch(directory: Path, index: int, expected: pd.DataFrame) -> dict[str, Any] | None:
    receipt = directory / f"batch_{index:06d}.json"
    if not receipt.exists():
        return None
    meta = read_json(receipt)
    if sha256_file(directory / f"batch_{index:06d}.pkl") != meta["sha256"]:
        raise ValueError("Stockfish batch checksum differs.")
    value = pd.read_pickle(directory / f"batch_{index:06d}.pkl")
    if list(value["features"].columns) != KEYS + list(BAND_COLUMNS) or key_digest(value["features"]) != key_digest(expected):
        raise ValueError("Stockfish batch keys or feature schema differs.")
    probabilities = value["features"][list(BAND_COLUMNS)].to_numpy()
    if (not np.isfinite(probabilities).all() or (probabilities < 0).any()
            or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-6, rtol=0)):
        raise ValueError("Stockfish batch probabilities are invalid.")
    if read_json(directory / "identity.json")["version"] >= 2:
        candidates, selection = value["candidates"], value["selection"]
        ucis = [item["uci"] for item in candidates]
        if (ucis != selection["selected_moves"] or len(set(ucis)) != len(ucis)
                or len(ucis) != meta["candidate_count"] or not ucis):
            raise ValueError("Stockfish batch selected-move coverage differs.")
        mass = math.fsum(item["maia_probability"] for item in candidates)
        expected_mass = selection["evaluated_probability_mass"]
        rebuilt = np.zeros(len(BAND_COLUMNS))
        for item in candidates:
            if (not math.isfinite(item["score_pawns"])
                    or not np.isclose(item["conditional_probability"], item["maia_probability"] / mass)):
                raise ValueError("Stockfish candidate score or conditional probability differs.")
            rebuilt[item["band_index"]] += item["conditional_probability"]
        if (not np.isclose(mass / selection["policy_total_mass"], expected_mass)
                or not np.allclose(probabilities[0], rebuilt, atol=1e-6, rtol=0)):
            raise ValueError("Stockfish candidate probability mass differs.")
    return value


def extract(maia_extension: Path, output: Path, engine_path: Path, bands: list[dict[str, Any]], *,
            nodes: int = DEFAULT_NODES, workers: int = 12, hash_mb: int = 256, pilot_positions: int | None = 50,
            policy_mass: float = DEFAULT_POLICY_MASS, selected_keys: pd.DataFrame | None = None,
            seed: int = 42, deadline: float = math.inf, progress=lambda event: None) -> Path:
    """Create/resume a sealed engine sidecar from a completed Maia extension."""
    if workers < 1 or pilot_positions is not None and pilot_positions < 1:
        raise ValueError("Workers and pilot positions must be positive.")
    if not math.isfinite(policy_mass) or not 0 < policy_mass <= 1:
        raise ValueError("Policy mass must be finite and in (0, 1].")
    completion = read_json(maia_extension / "completion.json")
    if completion.get("status") != "complete":
        raise ValueError("Maia extension must be complete before Stockfish extraction.")

    def verify_source(name):
        if (name not in completion["files"]
                or sha256_file(maia_extension / name) != completion["files"][name]):
            raise ValueError(f"Maia source seal is corrupt: {name}.")

    # Verify every source file consumed, before deserializing cached policies.
    for name in ("identity.json", "context.pkl", "split_game_ids.csv"):
        verify_source(name)
    identity_maia = read_json(maia_extension / "identity.json")
    context = pd.read_pickle(maia_extension / "context.pkl").reset_index(names="_maia_row")
    if key_digest(context) != identity_maia["keys"] or len(context) != identity_maia["row_count"]:
        raise ValueError("Maia context keys differ from its identity.")
    split = pd.read_csv(maia_extension / "split_game_ids.csv")
    clock = pd.to_numeric(context["own_pre_move_clock_seconds"], errors="coerce")
    selected = context.loc[clock.ge(30)].merge(split, on="game_id", how="left", validate="many_to_one")
    if selected.preassigned_data_split.isna().any():
        raise ValueError("Maia split assignments do not cover all eligible games.")
    eligible_positions = len(selected)
    if pilot_positions is not None:
        selected = selected.loc[selected.preassigned_data_split.eq("train")]
        selected = selected.iloc[np.random.default_rng(seed).permutation(len(selected))[:pilot_positions]]
    if selected_keys is not None:
        key_digest(selected_keys)
        selected = selected_keys[KEYS].merge(selected, on=KEYS, how="left", validate="one_to_one")
        if selected["_maia_row"].isna().any():
            raise ValueError("Requested stability keys are outside the eligible pilot sample.")
    selected = selected.sort_values(KEYS).reset_index(drop=True)
    if selected.empty:
        raise ValueError("No known pre-move clocks of at least 30 seconds were eligible.")
    batch_size = int(identity_maia["batch_size"])
    policies: dict[tuple[int, int], dict[str, float]] = {}
    for batch_index, group in selected.groupby(selected["_maia_row"] // batch_size, sort=True):
        verify_source(f"batch_{int(batch_index):06d}.pkl")
        cached = pd.read_pickle(maia_extension / f"batch_{int(batch_index):06d}.pkl")
        for _, row in group.iterrows():
            offset = int(row["_maia_row"]) % batch_size
            keys = tuple(cached["features"].iloc[offset][KEYS])
            if keys != (row["game_id"], row["ply_number"]):
                raise ValueError("Maia policy cache no longer aligns with its context rows.")
            if cached["moves"][offset]["fen"] != row["pre_fen"]:
                raise ValueError("Maia policy FEN differs from its context.")
            policies[keys] = cached["moves"][offset]["policy"]
    provenance = engine_provenance(engine_path, hash_mb=hash_mb, threads=1, nodes=nodes)
    identity = {"version": VERSION, "maia_extension": str(maia_extension.resolve()),
                "maia_seal_sha256": sha256_file(maia_extension / "completion.json"),
                "maia_identity": identity_maia, "engine": provenance, "bands": bands,
                "clock_filter": {"minimum_pre_move_seconds": 30, "missing": "excluded"},
                "pilot_positions": pilot_positions, "seed": seed, "keys": key_digest(selected),
                "row_count": len(selected), "workers": workers,
                "eligible_positions": eligible_positions,
                "candidate_selection": {"cumulative_probability": policy_mass,
                                        "order": "descending probability then UCI",
                                        "normalization": "conditional on evaluated moves"},
                "search": "after candidate move; fresh game per candidate",
                "source_sha256": sha256_file(Path(__file__))}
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
                                        nodes=nodes, hash_mb=hash_mb, bands=bands,
                                        policy_mass=policy_mass, deadline=deadline)

    complete = len(selected) - len(pending)
    resumed_rows = complete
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
                policy = policies[(int(row.game_id), int(row.ply_number))]
                total_mass = math.fsum(policy.values())
                retained_mass = math.fsum(item["maia_probability"] for item in candidates) / total_mass
                selection = {"selected_moves": [item["uci"] for item in candidates],
                             "legal_move_count": len(policy), "policy_total_mass": total_mass,
                             "evaluated_probability_mass": retained_mass,
                             "omitted_probability_mass": max(0.0, 1.0 - retained_mass)}
                _atomic_pickle(artifact, {"features": values, "candidates": candidates,
                                          "selection": selection})
                write_json(output / f"batch_{index:06d}.json", {"sha256": sha256_file(artifact),
                           "keys": key_digest(values), "rows": 1, "candidate_count": len(candidates)})
                complete += 1
                event = {"phase": "maia_stockfish_features", "completed_rows": complete,
                         "total_rows": len(selected), "elapsed_seconds": time.monotonic() - started}
                write_json(output / "progress.json", event)
                progress(event)
    files = {path.name: sha256_file(path) for path in output.iterdir() if path.suffix in {".json", ".pkl", ".csv"} and path.name not in {"progress.json", "supervision.json", "pilot_report.json", "completion.json"}}
    write_json(output / "completion.json", {"status": "complete", "files": files,
               "elapsed_seconds": time.monotonic() - started, "resumed_rows": resumed_rows})
    return output


def load_extension(directory: Path, expected: pd.DataFrame | None = None) -> pd.DataFrame:
    seal = read_json(directory / "completion.json")
    if seal.get("status") != "complete":
        raise ValueError("Stockfish sidecar is incomplete.")
    for name, digest in seal["files"].items():
        if Path(name).name != name or sha256_file(directory / name) != digest:
            raise ValueError("Stockfish sidecar seal is corrupt.")
    identity = read_json(directory / "identity.json")
    required = {"identity.json", "selected_positions.csv"} | {
        f"batch_{index:06d}.{suffix}" for index in range(identity["row_count"])
        for suffix in ("json", "pkl")}
    if not required.issubset(seal["files"]):
        raise ValueError("Stockfish sidecar seal is missing required files.")
    selected = pd.read_csv(directory / "selected_positions.csv")
    rows = []
    for index in range(identity["row_count"]):
        cached = _load_batch(directory, index, selected.iloc[[index]][KEYS])
        if cached is None:
            raise ValueError("Stockfish sidecar has a missing batch.")
        rows.append(cached["features"])
    frame = pd.concat(rows, ignore_index=True)
    if key_digest(frame) != identity["keys"]:
        raise ValueError("Stockfish sidecar key coverage differs.")
    if expected is not None and key_digest(expected) != key_digest(frame):
        raise ValueError("Stockfish sidecar does not cover the requested rows exactly.")
    return frame


def _candidates(directory: Path) -> pd.DataFrame:
    keys = pd.read_csv(directory / "selected_positions.csv")
    rows = []
    for index, key in enumerate(keys[KEYS].to_dict("records")):
        cached = pd.read_pickle(directory / f"batch_{index:06d}.pkl")
        rows.extend({**key, **item} for item in cached["candidates"])
    return pd.DataFrame(rows)


def measure_drift(reference: Path, comparison: Path) -> dict[str, Any]:
    """Pair exact positions and shared candidates; never compare unmatched rows."""
    low, high = load_extension(reference), load_extension(comparison)
    joined = low.merge(high, on=KEYS, suffixes=("_low", "_high"), validate="one_to_one")
    if len(joined) != len(high) or joined.empty:
        raise ValueError("Drift comparison keys must be a nonempty subset of the reference.")
    delta = np.abs(joined[[f"{name}_low" for name in BAND_COLUMNS]].to_numpy()
                   - joined[[f"{name}_high" for name in BAND_COLUMNS]].to_numpy())
    candidates = _candidates(reference).merge(_candidates(comparison), on=KEYS + ["uci"],
                                             suffixes=("_low", "_high"), validate="one_to_one")
    score_delta = np.abs(candidates.score_pawns_low - candidates.score_pawns_high)
    return {"positions": len(joined), "paired_candidate_moves": len(candidates),
            "mean_absolute_band_probability_drift": float(delta.mean()),
            "maximum_absolute_band_probability_drift": float(delta.max()),
            "mean_total_variation_distance": float((delta.sum(axis=1) / 2).mean()),
            "per_band_mean_absolute_drift": dict(zip(BAND_COLUMNS, map(float, delta.mean(axis=0)), strict=True)),
            "mean_absolute_score_drift_pawns": float(score_delta.mean()),
            "maximum_absolute_score_drift_pawns": float(score_delta.max()),
            "candidate_band_change_fraction": float((candidates.band_index_low != candidates.band_index_high).mean()),
            "comparison_median_depth": float(candidates.depth_high.median())}


def pilot(maia_extension: Path, output: Path, engine_path: Path, bands: list[dict[str, Any]], *,
          nodes: int = DEFAULT_NODES, stability_nodes: int = 1_000_000, workers: int = 12,
          policy_mass: float = DEFAULT_POLICY_MASS,
          hash_mb: int = 256, positions: int = 50, seed: int = 42, deadline: float = math.inf,
          progress=lambda event: None) -> Path:
    """Separate deeper-search drift from candidate-truncation drift on ten keys."""
    if stability_nodes <= nodes:
        raise ValueError("Stability nodes must exceed the pilot node budget.")
    extract(maia_extension, output, engine_path, bands, nodes=nodes, workers=workers, hash_mb=hash_mb,
            pilot_positions=positions, seed=seed, policy_mass=policy_mass, deadline=deadline, progress=progress)
    low = load_extension(output)
    paired_keys = low[KEYS].head(min(10, len(low)))
    stability = output / f"stability_{stability_nodes}_nodes"
    extract(maia_extension, stability, engine_path, bands, nodes=stability_nodes, workers=workers,
            hash_mb=hash_mb, pilot_positions=positions, selected_keys=paired_keys, policy_mass=policy_mass,
            seed=seed, deadline=deadline, progress=progress)
    all_moves = output / f"all_moves_{nodes}_nodes"
    extract(maia_extension, all_moves, engine_path, bands, nodes=nodes, workers=workers,
            hash_mb=hash_mb, pilot_positions=positions, selected_keys=paired_keys, policy_mass=1.0,
            seed=seed, deadline=deadline, progress=progress)
    candidates = _candidates(output)
    selection = [pd.read_pickle(output / f"batch_{i:06d}.pkl")["selection"] for i in range(len(low))]
    eligible_positions = read_json(output / "identity.json")["eligible_positions"]
    pilot_completion = read_json(output / "completion.json")
    pilot_seconds = pilot_completion["elapsed_seconds"]
    search_drift = measure_drift(output, stability)
    report = {"status": "complete", "positions": len(low), "stability_positions": len(paired_keys),
              "nodes": {"pilot": nodes, "stability": stability_nodes},
              "policy_mass": policy_mass, "normalization": "conditional on evaluated moves",
              "search_budget_drift": search_drift,
              "candidate_selection_drift": measure_drift(output, all_moves),
              "mean_absolute_band_probability_drift": search_drift["mean_absolute_band_probability_drift"],
              "maximum_absolute_band_probability_drift": search_drift["maximum_absolute_band_probability_drift"],
              "pilot_seconds": pilot_seconds,
              "resumed_rows": pilot_completion["resumed_rows"],
              "stability_seconds": read_json(stability / "completion.json")["elapsed_seconds"],
              "all_move_reference_seconds": read_json(all_moves / "completion.json")["elapsed_seconds"],
              "mean_evaluated_probability_mass": float(np.mean([s["evaluated_probability_mass"] for s in selection])),
              "maximum_omitted_probability_mass": float(max(s["omitted_probability_mass"] for s in selection)),
              "legal_candidate_moves": sum(s["legal_move_count"] for s in selection),
              "candidate_moves": len(candidates), "median_depth": float(candidates.depth.median()),
              "mate_score_candidates": int(candidates.is_mate.sum()),
              "eligible_positions": eligible_positions,
              "projected_full_seconds_at_pilot_rate": (
                  float(pilot_seconds * eligible_positions / len(low))
                  if not pilot_completion["resumed_rows"] else None),
              "limitations": "Ten-position diagnostics, not acceptance criteria. Loss is relative to the best evaluated candidate; omitted moves can change that reference. Runtime extrapolation excludes stability/reference passes."}
    write_json(output / "pilot_report.json", report)
    return output


def join_extension(base: pd.DataFrame, extension: pd.DataFrame) -> pd.DataFrame:
    if any(column in base for column in BAND_COLUMNS) or key_digest(base) != key_digest(extension):
        raise ValueError("Stockfish extension join requires identical ordered keys and new columns.")
    return pd.concat([base.reset_index(drop=True), extension[list(BAND_COLUMNS)].reset_index(drop=True)], axis=1)

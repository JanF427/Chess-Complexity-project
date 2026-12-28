"""Durable local run controller with exact checkpoint handoff and a process-held lock.

Start with ``python -m chess_complexity.run_jobs start --help``. All run-specific
state lives in the ignored logs directory; terminal/session PIDs are not run identities.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import multiprocessing
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
import uuid
from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from chess_complexity.config import load_config, validate_config
from chess_complexity.paths import find_project_root


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(".writing")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(temporary, path)


@contextmanager
def run_lock(path: Path):
    """OS releases the lock on exit/crash; a leftover lock file is harmless."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == "nt":
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle, fcntl.LOCK_UN)


def workspace_lock_path(root: Path) -> Path:
    return root / "results" / "new results" / "logs" / "supervised_run.lock"


def own_child_processes() -> Any:
    """Keep children in a Windows Job; controller exit also ends its worker tree."""
    if os.name != "nt":
        return None
    from ctypes import wintypes

    class BasicLimits(ctypes.Structure):
        _fields_ = [
            ("process_time", ctypes.c_int64), ("job_time", ctypes.c_int64),
            ("flags", wintypes.DWORD), ("min_ws", ctypes.c_size_t),
            ("max_ws", ctypes.c_size_t), ("active", wintypes.DWORD),
            ("affinity", ctypes.c_size_t), ("priority", wintypes.DWORD),
            ("scheduling", wintypes.DWORD),
        ]

    class IoCounters(ctypes.Structure):
        _fields_ = [(name, ctypes.c_uint64) for name in (
            "read_ops", "write_ops", "other_ops", "read_bytes", "write_bytes", "other_bytes",
        )]

    class ExtendedLimits(ctypes.Structure):
        _fields_ = [
            ("basic", BasicLimits), ("io", IoCounters),
            ("process_memory", ctypes.c_size_t), ("job_memory", ctypes.c_size_t),
            ("peak_process", ctypes.c_size_t), ("peak_job", ctypes.c_size_t),
        ]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    kernel.CreateJobObjectW.restype = wintypes.HANDLE
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.SetInformationJobObject.argtypes = [
        wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
    ]
    kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    handle = kernel.CreateJobObjectW(None, None)
    limits = ExtendedLimits()
    limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not handle or not kernel.SetInformationJobObject(handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
        raise ctypes.WinError(ctypes.get_last_error())
    if not kernel.AssignProcessToJobObject(handle, kernel.GetCurrentProcess()):
        raise ctypes.WinError(ctypes.get_last_error())
    # Do not close this handle: the OS closes it on controller exit, reaping descendants.
    return handle


def resources(root: Path) -> dict[str, Any]:
    info: dict[str, Any] = {
        "logical_cpus": os.cpu_count(), "free_disk_bytes": shutil.disk_usage(root).free,
        "device": "cpu", "python": sys.version, "executable": sys.executable,
    }
    if os.name == "nt":
        class MemoryStatus(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                (name, ctypes.c_uint64) for name in (
                    "total", "available", "total_page", "available_page", "total_virtual",
                    "available_virtual", "extended",
                )
            ]
        memory = MemoryStatus()
        memory.length = ctypes.sizeof(memory)
        if not ctypes.WinDLL("kernel32").GlobalMemoryStatusEx(ctypes.byref(memory)):
            raise ctypes.WinError()
        info.update(total_memory_bytes=memory.total, available_memory_bytes=memory.available)
    return info


class JobState:
    def __init__(self, directory: Path):
        self.directory = directory
        self.mutex = threading.Lock()
        self.stop = threading.Event()
        self.data: dict[str, Any] = {
            "status": "starting", "controller_pid": os.getpid(), "started_at": now(),
        }

    def update(self, event: dict[str, Any]) -> None:
        with self.mutex:
            if "phase" in event:
                self.data["progress"] = event
            self.data.update({k: v for k, v in event.items() if k in (
                "status", "checkpoint", "comparison", "error", "resources", "worker_processes",
            )})
            self.data.update(heartbeat_at=now(), controller_cpu_seconds=time.process_time())
            write_json(self.directory / "status.json", self.data)
            with (self.directory / "events.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"time": now(), **event}) + "\n")
            print(json.dumps({"time": now(), **event}), flush=True)

    def heartbeat(self) -> None:
        while not self.stop.wait(10):
            self.update({"heartbeat": True})


def probe_worker(value: int) -> tuple[int, int]:
    time.sleep(1)
    return os.getpid(), value * value


def execute_job(directory: Path, launch: dict[str, Any], state: JobState) -> bool:
    """Only the returned, completed checkpoint can be handed to the next stage."""
    from chess_complexity.checkpoints import create_checkpoint, load_checkpoint, sha256_file
    from chess_complexity.modeling.training import (
        benchmark_baselines,
        benchmark_classification_strategies,
    )
    from chess_complexity.modeling.tuning import benchmark_tuning_methods, tune_lightgbm

    _validate_strategy_inputs(launch["mode"], launch.get("checkpoint"), launch.get("outer_split_file"),
                              launch.get("inner_split_file"), launch.get("tuning_folds_file"))
    config = load_config(directory / "config.toml", project_root=Path(launch["project_root"]))
    validate_config(config, require_data=True)
    if config.runtime.device != "cpu":
        raise ValueError("This launcher supports CPU runs only.")
    state.update({"status": "running", "resources": resources(config.paths.project_root)})
    if launch["mode"] in {"stepwise", "stepwise-smoke"}:
        from chess_complexity.modeling.stepwise import run_stepwise
        return run_stepwise(directory, launch, config, state.update)
    if launch["mode"] in {"board76", "board76-smoke"}:
        from chess_complexity.modeling.distill76 import run as extract_board76
        return extract_board76(directory, launch, config, state.update)
    if launch["mode"] in {"history56", "history56-smoke"}:
        from chess_complexity.history_run import run as extract_history
        return extract_history(directory, launch, config, state.update)
    if launch["mode"] in {"complexity32", "complexity32-smoke", "direct4", "direct4-smoke"}:
        from chess_complexity.modeling.complexity32 import run_suite
        return run_suite(directory, launch, config, state.update)
    if launch["mode"] == "probe":
        state.update({"phase": "launch_probe"})
        with multiprocessing.get_context("spawn").Pool(2) as pool:
            results = pool.map(probe_worker, range(4))
        state.update({"phase": "probe_workers_complete", "worker_results": results})
        time.sleep(12)  # Verify survival across launcher exit and a controller heartbeat.
        return True
    if launch["mode"] == "maia-train":
        from chess_complexity.modeling.training import train_checkpoint

        reference = Path(launch["reference_run"])
        saved = json.loads((reference / "training_config.json").read_text(encoding="utf-8"))
        if saved.get("model_family") != "lightgbm" or saved.get("classification_strategy") != "multiclass":
            raise ValueError("Maia training requires a completed multiclass LightGBM reference run.")
        controls = {"objective", "random_state", "n_jobs", "verbosity", "fitted_booster_parameters"}
        parameters = {
            name: {key: value for key, value in saved[f"{name}_parameters"].items() if key not in controls}
            for name in ("regression", "classification")
        }
        state.update({"phase": "maia_training_start", "worker_processes": config.runtime.worker_threads})
        model_run = train_checkpoint(
            Path(launch["checkpoint"]), config, split_file=Path(launch["outer_split_file"]),
            model_family="lightgbm", classification_strategy="multiclass",
            feature_extension=Path(launch["feature_extension"]),
            regression_parameters=parameters["regression"],
            classification_parameters=parameters["classification"],
            tuning_metadata={
                "mode": "reused_fixed_parameters",
                "reference_run": str(reference),
                "reference_manifest_sha256": sha256_file(reference / "artifact_manifest.json"),
            }, progress=state.update,
        )
        state.update({"phase": "maia_training_finished", "model_run": str(model_run)})
        return True
    if launch["mode"] in {"maia-pilot", "maia-full", "maia-benchmark", "maia-extract"}:
        from chess_complexity.maia.experiment import supervised
        mode = {"maia-pilot": "pilot", "maia-full": "full", "maia-benchmark": "benchmark",
                "maia-extract": "standalone"}[launch["mode"]]
        extension = (
            Path(launch["feature_extension"])
            if mode == "standalone" and launch.get("feature_extension") is not None
            else directory / "maia_extension"
            if mode in {"pilot", "full", "standalone"}
            else Path(launch["feature_extension"])
        )
        options = {
            "config": config, "checkpoint": Path(launch["checkpoint"]),
            "extension": extension, "output": directory / "maia_comparison",
            "pilot": mode == "pilot",
        }
        if mode in {"pilot", "full"}:
            options.update(baseline=Path(launch["baseline_run"]),
                           outer_split=Path(launch["outer_split_file"]),
                           weights=Path(launch["maia_weights"]))
        elif mode == "standalone":
            options.update(weights=Path(launch["maia_weights"]))
        complete = supervised(mode, options, launch["benchmark_minutes"], progress=state.update)
        state.update({"phase": "maia_experiment_finished", "extension": str(extension),
                      "comparison": str(directory / "maia_comparison")})
        return complete
    if launch["mode"] == "maia-stockfish-pilot":
        from chess_complexity.maia.stockfish import pilot
        bands = [band.__dict__ for band in config.targets.bands]
        output = directory / "maia_stockfish_extension"
        complete = True
        try:
            pilot(Path(launch["maia_extension"]), output, Path(launch["stockfish_engine"]), bands,
                  nodes=launch["stockfish_nodes"], workers=launch["extraction_workers"],
                  stability_nodes=launch["stockfish_stability_nodes"],
                  policy_mass=launch["stockfish_policy_mass"],
                  hash_mb=launch["stockfish_hash_mb"], positions=launch["pilot_positions"],
                  deadline=time.monotonic() + launch["benchmark_minutes"] * 60, progress=state.update)
        except TimeoutError:
            complete = False
        state.update({"phase": "maia_stockfish_pilot_finished", "extension": str(output)})
        return complete
    checkpoint = launch.get("checkpoint")
    if checkpoint is not None and launch["mode"] == "extract":
        load_checkpoint(Path(checkpoint), config)
    if checkpoint is None:
        extraction = replace(config, runtime=replace(
            config.runtime, worker_threads=launch["extraction_workers"],
        ))
        state.update({"phase": "extract_start", "worker_processes": extraction.runtime.worker_threads})
        checkpoint = str(create_checkpoint(extraction, progress=state.update))
    state.update({"phase": "checkpoint_ready", "checkpoint": checkpoint})
    if launch["mode"] == "extract":
        return True
    if launch["mode"] == "classification-strategy-benchmark":
        outer_split = launch.get("outer_split_file")
        if outer_split is None:
            raise ValueError("Classification strategy benchmark requires an outer split file.")
        state.update({"phase": "classification_strategy_benchmark_start"})
        comparison, complete = benchmark_classification_strategies(
            Path(checkpoint), config, outer_split_file=Path(outer_split),
            time_budget_minutes=launch["benchmark_minutes"], progress=state.update,
        )
        state.update({"phase": "classification_strategy_benchmark_finished", "comparison": str(comparison)})
        return complete
    if launch["mode"] == "automl":
        state.update({"phase": "automl_start"})
        comparison, complete = tune_lightgbm(
            Path(checkpoint), config, outer_split_file=Path(launch["outer_split_file"]),
            inner_split_file=Path(launch["inner_split_file"]), time_budget_minutes=launch["benchmark_minutes"],
            progress=state.update,
        )
        state.update({"phase": "automl_finished", "comparison": str(comparison)})
        return complete
    if launch["mode"] == "tuning-method-benchmark":
        state.update({"phase": "tuning_method_benchmark_start"})
        comparison, complete = benchmark_tuning_methods(
            Path(checkpoint), config, outer_split_file=Path(launch["outer_split_file"]),
            inner_split_file=Path(launch["inner_split_file"]),
            tuning_folds_file=Path(launch["tuning_folds_file"]),
            time_budget_minutes=launch["benchmark_minutes"], progress=state.update,
        )
        state.update({"phase": "tuning_method_benchmark_finished", "comparison": str(comparison)})
        return complete
    state.update({"phase": "benchmark_start"})
    comparison, complete = benchmark_baselines(
        Path(checkpoint), config, time_budget_minutes=launch["benchmark_minutes"],
        progress=state.update,
    )
    state.update({"phase": "benchmark_finished", "comparison": str(comparison)})
    return complete


def run(directory: Path) -> int:
    launch = json.loads((directory / "launch.json").read_text(encoding="utf-8"))
    state = JobState(directory)
    heartbeat = threading.Thread(target=state.heartbeat, daemon=True)
    try:
        with run_lock(Path(launch["lock_file"])):
            job_handle = own_child_processes()
            state.update({"phase": "controller_started", "job_object": job_handle is not None})
            heartbeat.start()
            complete = execute_job(directory, launch, state)
            state.stop.set()
            heartbeat.join()
            state.update({"status": "complete" if complete else "incomplete", "phase": "finished"})
            return 0 if complete else 1
    except Exception as exc:  # noqa: BLE001 - persist third-party failures before exit.
        state.stop.set()
        if heartbeat.is_alive():
            heartbeat.join()
        state.update({"status": "failed", "error": f"{type(exc).__name__}: {exc}"})
        traceback.print_exc()
        return 1


def _validate_strategy_inputs(mode: str, checkpoint: Any, outer_split_file: Any, inner_split_file: Any = None,
                              tuning_folds_file: Any = None) -> None:
    if mode in {"classification-strategy-benchmark", "automl", "tuning-method-benchmark", "maia-pilot", "maia-full", "maia-train"}:
        if checkpoint is None or outer_split_file is None:
            raise ValueError("This benchmark requires an exact checkpoint and outer split file.")
        if not Path(checkpoint).is_dir() or not Path(outer_split_file).is_file():
            raise ValueError("Benchmark checkpoint directory or outer split file does not exist.")
    if mode == "maia-extract" and (checkpoint is None or not Path(checkpoint).is_dir()):
        raise ValueError("Standalone Maia extraction requires an exact checkpoint directory.")
    if mode == "automl" and (inner_split_file is None or not Path(inner_split_file).is_file()):
        raise ValueError("AutoML requires the saved T-04b inner split file.")
    if mode == "tuning-method-benchmark" and (
        inner_split_file is None or tuning_folds_file is None or not Path(inner_split_file).is_file()
        or not Path(tuning_folds_file).is_file()
    ):
        raise ValueError("Tuning-method benchmark requires saved T-04b inner split and T-05 tuning folds.")


def start(config_file: Path, *, workers: int, minutes: float, mode: str,
          checkpoint: Path | None = None, outer_split_file: Path | None = None,
          inner_split_file: Path | None = None, tuning_folds_file: Path | None = None,
          baseline_run: Path | None = None, maia_weights: Path | None = None,
          reference_run: Path | None = None,
          feature_extension: Path | None = None, maia_extension: Path | None = None,
          stockfish_engine: Path | None = None, stockfish_nodes: int = 500_000,
          stockfish_stability_nodes: int = 1_000_000, stockfish_policy_mass: float = 0.95,
          stockfish_hash_mb: int = 256, pilot_positions: int = 50,
          targets_dir: Path | None = None, history_extension: Path | None = None, project_root: Path | None = None) -> Path:
    if mode in {"stepwise", "stepwise-smoke"} and not all(
        p and p.is_dir() for p in (checkpoint, targets_dir, baseline_run)
    ):
        raise ValueError("Stepwise requires a checkpoint, targets directory and baseline run.")
    if mode.startswith("direct4") and not (baseline_run and baseline_run.is_dir()):
        raise ValueError("Provide the completed E31 suite as baseline.")
    if mode in {"complexity32", "complexity32-smoke", "direct4", "direct4-smoke"} and not all(
        p and p.is_dir() for p in (history_extension, feature_extension, reference_run)
    ):
        raise ValueError("Provide both extensions and the frozen stepwise reference.")
    _validate_strategy_inputs(mode, checkpoint, outer_split_file, inner_split_file, tuning_folds_file)
    root = (project_root or find_project_root()).resolve()
    config = load_config(config_file, project_root=root)
    validate_config(config, require_data=True)
    if workers < 1 or not math.isfinite(minutes) or minutes <= 0:
        raise ValueError("Workers and finite benchmark minutes must be positive.")
    if mode in {"board76", "board76-smoke"} and not all(
        p and p.is_dir() for p in (checkpoint, feature_extension, reference_run)
    ):
        raise ValueError("Board76 requires a checkpoint, corrected extension and reference run.")
    if mode in {"history56", "history56-smoke"} and (
        workers != 1 or not all(p and p.is_dir() for p in (feature_extension, reference_run))
    ):
        raise ValueError("History requires one worker, corrected keys and a split reference.")
    if mode == "maia-pilot" and (minutes > 30 or baseline_run is None or maia_weights is None
                                or not baseline_run.is_dir() or not maia_weights.is_file()):
        raise ValueError("Maia pilot requires a reference run, local weights, and at most 30 minutes.")
    if mode == "maia-full" and (baseline_run is None or maia_weights is None
                                or not baseline_run.is_dir() or not maia_weights.is_file()):
        raise ValueError("Full Maia experiment requires a reference run and local weights.")
    if mode == "maia-extract" and (checkpoint is None or maia_weights is None
                                   or not checkpoint.is_dir() or not maia_weights.is_file()):
        raise ValueError("Standalone Maia extraction requires an exact checkpoint and local weights.")
    if mode == "maia-extract" and feature_extension is not None and not feature_extension.is_dir():
        raise ValueError("A Maia extraction resume directory must already exist.")
    if mode == "maia-train" and (
        checkpoint is None or outer_split_file is None or feature_extension is None or reference_run is None
        or not checkpoint.is_dir() or not outer_split_file.is_file() or not feature_extension.is_dir()
        or not reference_run.is_dir()
    ):
        raise ValueError("Maia training requires checkpoint, saved game splits, sealed extension, and reference run.")
    if mode == "maia-benchmark" and (checkpoint is None or feature_extension is None
                                     or not checkpoint.is_dir() or not feature_extension.is_dir()):
        raise ValueError("Maia benchmark requires an exact checkpoint and completed extension.")
    if mode == "maia-stockfish-pilot" and (minutes > 30 or maia_extension is None or stockfish_engine is None
                                            or not maia_extension.is_dir() or not stockfish_engine.is_file()):
        raise ValueError("Stockfish pilot requires a completed Maia extension, an engine, and at most 30 minutes.")
    if mode == "maia-stockfish-pilot" and (
        stockfish_nodes <= 0 or stockfish_stability_nodes <= stockfish_nodes
        or stockfish_hash_mb <= 0 or pilot_positions <= 0
        or not math.isfinite(stockfish_policy_mass) or not 0 < stockfish_policy_mass <= 1
    ):
        raise ValueError("Stockfish pilot requires positive budgets, a larger stability budget, and policy mass in (0, 1].")
    jobs = config.paths.logs_dir / "run_jobs"
    jobs.mkdir(parents=True, exist_ok=True)
    lock_file = workspace_lock_path(root)
    if mode in {"history56", "history56-smoke"}:
        lock_file = config.paths.logs_dir / "history56.lock"
    if mode in {"complexity32", "complexity32-smoke", "direct4", "direct4-smoke"}:
        lock_file = config.paths.logs_dir / "complexity32.lock"
    with run_lock(lock_file):
        pass  # Fail before launching if another supervised job owns the workspace.
    directory = jobs / (datetime.now(UTC).strftime("%Y%m%d_%H%M%SZ") + "_" + uuid.uuid4().hex[:8])
    directory.mkdir()
    shutil.copyfile(config.source_file, directory / "config.toml")
    command = [sys.executable, "-u", "-m", "chess_complexity.run_jobs", "run", str(directory)]
    write_json(directory / "launch.json", {
        "project_root": str(root), "config_source": str(config.source_file),
        "extraction_workers": workers, "benchmark_minutes": minutes, "mode": mode,
        "checkpoint": str(checkpoint.resolve()) if checkpoint else None,
        "outer_split_file": str(outer_split_file.resolve()) if outer_split_file else None,
        "inner_split_file": str(inner_split_file.resolve()) if inner_split_file else None,
        "tuning_folds_file": str(tuning_folds_file.resolve()) if tuning_folds_file else None,
        "targets_dir": str(targets_dir.resolve()) if targets_dir else None,
        "history_extension": str(history_extension.resolve()) if history_extension else None,
        "baseline_run": str(baseline_run.resolve()) if baseline_run else None,
        "reference_run": str(reference_run.resolve()) if reference_run else None,
        "maia_weights": str(maia_weights.resolve()) if maia_weights else None,
        "feature_extension": str(feature_extension.resolve()) if feature_extension else None,
        "maia_extension": str(maia_extension.resolve()) if maia_extension else None,
        "stockfish_engine": str(stockfish_engine.resolve()) if stockfish_engine else None,
        "stockfish_nodes": stockfish_nodes, "stockfish_hash_mb": stockfish_hash_mb,
        "stockfish_stability_nodes": stockfish_stability_nodes,
        "stockfish_policy_mass": stockfish_policy_mass,
        "pilot_positions": pilot_positions,
        "lock_file": str(lock_file), "command": command,
    })
    kwargs: dict[str, Any] = {"cwd": root, "stdin": subprocess.DEVNULL, "close_fds": True}
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
        if mode in {"history56", "history56-smoke"}:
            kwargs["creationflags"] |= subprocess.BELOW_NORMAL_PRIORITY_CLASS
    else:
        kwargs["start_new_session"] = True
    # Popen argument lists are quoted by Python; no cmd/PowerShell interpolation is involved.
    with (directory / "stdout.log").open("xb") as stdout, (directory / "stderr.log").open("xb") as stderr:
        process = subprocess.Popen(command, stdout=stdout, stderr=stderr, **kwargs)
    print(f"Run directory: {directory}", flush=True)
    print(f"Launcher PID (may be a venv redirector): {process.pid}", flush=True)
    for _ in range(100):
        status_file = directory / "status.json"
        if status_file.exists():
            status = json.loads(status_file.read_text(encoding="utf-8"))
            print(json.dumps(status), flush=True)
            if status["status"] == "failed":
                raise RuntimeError(f"Controller failed: {status['error']}; see {directory}")
            return directory
        if process.poll() is not None:
            raise RuntimeError(f"Controller exited before acknowledgement; inspect {directory}")
        time.sleep(0.1)
    raise RuntimeError(f"No controller acknowledgement yet; inspect {directory} before retrying.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    launch_parser = commands.add_parser("start")
    launch_parser.add_argument("--config", type=Path, default=Path("configs/default.toml"))
    launch_parser.add_argument("--extraction-workers", type=int, default=8)
    launch_parser.add_argument("--benchmark-minutes", type=float, required=True)
    launch_parser.add_argument(
        "--mode", choices=("stepwise", "stepwise-smoke", "board76", "board76-smoke", "history56", "history56-smoke", "direct4", "direct4-smoke", "complexity32", "complexity32-smoke", "probe", "extract", "extract-benchmark", "classification-strategy-benchmark", "automl", "tuning-method-benchmark", "maia-pilot", "maia-full", "maia-benchmark", "maia-extract", "maia-train", "maia-stockfish-pilot"),
        default="extract-benchmark",
    )
    launch_parser.add_argument("--checkpoint", type=Path)
    launch_parser.add_argument("--outer-split-game-ids", type=Path)
    launch_parser.add_argument("--inner-split-game-ids", type=Path)
    launch_parser.add_argument("--tuning-fold-game-ids", type=Path)
    launch_parser.add_argument("--targets-dir", type=Path)
    launch_parser.add_argument("--history-extension", type=Path)
    launch_parser.add_argument("--baseline-run", type=Path)
    launch_parser.add_argument("--reference-run", type=Path)
    launch_parser.add_argument("--maia-weights", type=Path)
    launch_parser.add_argument("--feature-extension", type=Path)
    launch_parser.add_argument("--maia-extension", type=Path)
    launch_parser.add_argument("--stockfish-engine", type=Path)
    launch_parser.add_argument("--stockfish-nodes", type=int, default=500_000)
    launch_parser.add_argument("--stockfish-stability-nodes", type=int, default=1_000_000)
    launch_parser.add_argument("--stockfish-policy-mass", type=float, default=0.95)
    launch_parser.add_argument("--stockfish-hash-mb", type=int, default=256)
    launch_parser.add_argument("--pilot-positions", type=int, default=50)
    worker_parser = commands.add_parser("run")
    worker_parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.action == "run":
        return run(args.directory)
    start(args.config, workers=args.extraction_workers, minutes=args.benchmark_minutes,
          mode=args.mode, checkpoint=args.checkpoint, outer_split_file=args.outer_split_game_ids,
          inner_split_file=args.inner_split_game_ids, tuning_folds_file=args.tuning_fold_game_ids,
          baseline_run=args.baseline_run, targets_dir=args.targets_dir, history_extension=args.history_extension, maia_weights=args.maia_weights,
          reference_run=args.reference_run,
          feature_extension=args.feature_extension, maia_extension=args.maia_extension,
          stockfish_engine=args.stockfish_engine, stockfish_nodes=args.stockfish_nodes,
          stockfish_stability_nodes=args.stockfish_stability_nodes,
          stockfish_policy_mass=args.stockfish_policy_mass,
          stockfish_hash_mb=args.stockfish_hash_mb, pilot_positions=args.pilot_positions)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

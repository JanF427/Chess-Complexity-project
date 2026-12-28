import json
import multiprocessing
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import chess
import numpy as np
import pandas as pd
import pytest

from chess_complexity.checkpoints import create_checkpoint, extract_fen_matrix
from chess_complexity.config import load_config
from chess_complexity.features.fen import extract_fen_features
from chess_complexity.modeling.training import benchmark_baselines
from chess_complexity.paths import ProjectPaths
from chess_complexity.run_jobs import JobState, execute_job, run_lock, write_json


def test_batched_parallel_features_preserve_values_and_order():
    board = chess.Board()
    fens = []
    for uci in ("e2e4", "e7e5", "g1f3", "b8c6"):
        fens.append(board.fen())
        board.push_uci(uci)
    enabled = {"material_piece_count": True, "mobility": True}
    columns = list(extract_fen_features(fens[0], enabled))
    # Cross batch boundaries, including a partial last batch.
    fens = (fens * 17)[:65]
    expected = np.asarray([[extract_fen_features(fen, enabled)[key] for key in columns]
                           for fen in fens])
    events = []
    actual = extract_fen_matrix(fens, enabled, columns, 2, events.append)
    np.testing.assert_array_equal(actual, expected)
    assert events[-1]["completed"] == 65
    assert events[-1]["phase_eta_seconds"] == 0
    assert events[-1]["queued_batches"] == 0


def test_failed_feature_batch_is_not_silently_completed():
    with pytest.raises(ValueError):
        extract_fen_matrix(["invalid FEN"], {"mobility": True}, ["own_legal_moves"], 2)


def _lock_probe(path, result):
    try:
        with run_lock(path):
            result.put("acquired")
    except OSError:
        result.put("busy")


def test_os_lock_blocks_duplicate_and_is_released(tmp_path):
    context = multiprocessing.get_context("spawn")
    path = tmp_path / "run.lock"
    for held in (True, False):
        queue = context.Queue()
        if held:
            with run_lock(path):
                process = context.Process(target=_lock_probe, args=(path, queue))
                process.start()
                assert queue.get(timeout=20) == "busy"
                process.join(20)
        else:
            process = context.Process(target=_lock_probe, args=(path, queue))
            process.start()
            assert queue.get(timeout=20) == "acquired"
            process.join(20)
        assert process.exitcode == 0
        queue.close()
        process.close()


def test_checkpoint_handoff_is_exact_and_failure_prevents_benchmark(tmp_path):
    config = Path("configs/smoke_m1_t04a.toml").resolve()
    (tmp_path / "config.toml").write_bytes(config.read_bytes())
    launch = {"project_root": str(Path.cwd()), "mode": "extract-benchmark",
              "extraction_workers": 2, "benchmark_minutes": 1}
    exact = tmp_path / "exact_checkpoint"
    comparison = tmp_path / "comparison"
    state = JobState(tmp_path)
    with patch("chess_complexity.checkpoints.create_checkpoint", return_value=exact), patch(
        "chess_complexity.modeling.training.benchmark_baselines", return_value=(comparison, True),
    ) as benchmark:
        assert execute_job(tmp_path, launch, state)
        assert benchmark.call_args.args[0] == exact
    with patch("chess_complexity.checkpoints.create_checkpoint", side_effect=RuntimeError("failed")), patch(
        "chess_complexity.modeling.training.benchmark_baselines",
    ) as benchmark:
        with pytest.raises(RuntimeError, match="failed"):
            execute_job(tmp_path, launch, state)
        benchmark.assert_not_called()


def test_controller_probe_completes_with_workers_and_heartbeat(tmp_path):
    # Test only launch/process mechanics: no dataset processing, extraction or training.
    root = Path.cwd()
    (tmp_path / "config.toml").write_bytes((root / "configs/smoke_m1_t04a.toml").read_bytes())
    write_json(tmp_path / "launch.json", {
        "project_root": str(root), "lock_file": str(tmp_path / "run.lock"), "mode": "probe",
    })
    with (tmp_path / "stdout.log").open("w") as output:
        process = subprocess.Popen(
            [sys.executable, "-u", "-m", "chess_complexity.run_jobs", "run", str(tmp_path)],
            stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
        )
        try:
            assert process.wait(timeout=50) == 0, (tmp_path / "stdout.log").read_text()
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=10)
    status = json.loads((tmp_path / "status.json").read_text())
    events = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert status["status"] == "complete"
    assert any(event.get("heartbeat") for event in events)
    assert any(event.get("phase") == "probe_workers_complete" for event in events)


def test_stage_progress_does_not_confuse_heartbeat_with_rows(tmp_path):
    state = JobState(tmp_path)
    state.update({"phase": "extract_fen_features", "completed": 32, "total": 100})
    state.update({"heartbeat": True})
    status = json.loads((tmp_path / "status.json").read_text())
    assert status["progress"]["completed"] == 32


def test_actual_detached_start_survives_launcher_exit(tmp_path):
    config_file = tmp_path / "config.toml"
    config_file.write_bytes(Path("configs/smoke_m1_t04a.toml").read_bytes())
    data = tmp_path / "data" / "data_higher_ELO.csv"
    data.parent.mkdir()
    data.write_text("probe-only placeholder")
    code = (
        "import sys; from pathlib import Path; from chess_complexity.run_jobs import start; "
        "start(Path(sys.argv[1]), workers=2, minutes=1, mode='probe', project_root=Path(sys.argv[2]))"
    )
    launcher = subprocess.run([sys.executable, "-c", code, str(config_file), str(tmp_path)],
                              capture_output=True, text=True, timeout=30, check=False)
    assert launcher.returncode == 0, launcher.stdout + launcher.stderr
    directories = list((tmp_path / "results" / "new results" / "logs" / "run_jobs").iterdir())
    assert len(directories) == 1
    status_file = directories[0] / "status.json"
    initial = json.loads(status_file.read_text())
    deadline = time.monotonic() + 45
    while time.monotonic() < deadline:
        status = json.loads(status_file.read_text())
        if status["status"] in {"complete", "failed"}:
            break
        time.sleep(.2)
    assert status["status"] == "complete", status
    assert status["heartbeat_at"] > initial["heartbeat_at"]


def test_benchmark_uses_persisted_split_and_reports_completion(tmp_path):
    source = tmp_path / "synthetic.csv"
    rows = []
    for game in range(3):
        board = chess.Board()
        for ply in range(26):
            turn = "w" if board.turn else "b"
            fullmove = board.fullmove_number
            uci = ("g1f3", "g8f6", "f3g1", "f6g8")[ply % 4]
            board.push_uci(uci)
            rows.append({
                "GameNum": game, "GameID": str(game), "TimeControl": "180+0",
                "WhiteElo": 2400, "BlackElo": 2400, "MoveNumber": fullmove,
                "Player": turn, "MoveUCI": uci, "FEN": board.fen(),
                "CPL": (0.1, 0.5, 1.5, 3.0, 6.0)[ply % 5],
            })
    pd.DataFrame(rows).to_csv(source, index=False)
    base = load_config("configs/default_original.toml")
    config = replace(
        base, sample_games=3, sample_games_randomly=False,
        split=replace(base.split, train_games=1, calibration_games=1, test_games=1),
        features=replace(base.features, fen_feature_groups=("material_piece_count",)),
        runtime=replace(base.runtime, worker_threads=1),
        paths=ProjectPaths(tmp_path, source, tmp_path / "results", tmp_path / "models",
                           tmp_path / "fens", tmp_path / "logs"),
    )
    checkpoint = create_checkpoint(config)
    events = []
    suite, complete = benchmark_baselines(
        checkpoint, config, families=("dummy",), time_budget_minutes=1, progress=events.append,
    )
    assert complete
    record = pd.read_csv(suite / "baseline_comparison.csv").iloc[0]
    assert record["status"] == "complete"
    assert (suite / "split_game_ids.csv").read_bytes() == (
        Path(record["model_run"]) / "split_game_ids.csv"
    ).read_bytes()
    assert events[0]["family"] == "dummy"

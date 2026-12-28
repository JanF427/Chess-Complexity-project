"""Synthetic handoff rows and a fake UCI engine. No real Stockfish or dataset needed."""

import csv
import io
import json
import sys
from contextlib import ExitStack, nullcontext
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from threading import Event

import chess.engine
import pytest

from chess_complexity.data import process_maia_stockfish as sf


def example(black=False):
    board = chess.Board()
    if black:
        board.push_uci("e2e4")
    moves = sorted(move.uci() for move in board.legal_moves)
    row = {
        "GameID": "fixture",
        "ply_number": "3" if black else "2",
        "preassigned_data_split": "train",
        "pre_fen": board.fen(),
        "Player": "b" if black else "w",
        "MoveUCI": moves[8],
        "maia_status": "ok",
        "maia_move_count": "6",
        "Eval": "-0.20",
        "CPL": "0.30",
    }
    board.push_uci(row["MoveUCI"])
    row["FEN"] = board.fen()
    for n, move in enumerate(moves[2:8], 1):
        row[f"maia_move_{n}"] = move
        row[f"maia_probability_{n}"] = "0.16"
    return row, moves


class FakeEngine:
    id = {"name": "Stockfish fixture"}

    def __init__(self):
        self.calls = []
        self.interrupt = False

    def configure(self, options):
        assert options == {"Threads": 1, "Hash": 256}

    def analyse(self, board, limit, *, multipv, game):
        if self.interrupt:
            raise RuntimeError("interrupted")
        assert limit.nodes is None and limit.time is None
        self.calls.append((board.copy(), multipv, limit.depth, game))
        if multipv == 5:
            # Discovery results deliberately omit scores to catch accidental reuse.
            moves = sorted(board.legal_moves, key=lambda move: move.uci())
            return [{"pv": [move]} for move in moves[:5]]
        assert multipv == 1
        return [{
            "score": chess.engine.PovScore(chess.engine.Cp(42), board.turn),
            "nodes": 456, "depth": 11,
        }]


def test_stalled_uci_process_is_closed_and_row_retried(monkeypatch):
    # Launch a real pipe-based engine that ignores "go" and "stop".
    stalled = """
import sys, time
for command in sys.stdin:
    if command.startswith("uci") and command.strip() == "uci":
        print("id name Stockfish fixture")
        for option in ("Threads", "Hash", "MultiPV"):
            print(f"option name {option} type spin default 1 min 1 max 1024")
        print("uciok", flush=True)
    elif command.startswith("isready"):
        print("readyok", flush=True)
    elif command.startswith("go"):
        time.sleep(5)
        break
"""
    engines = []
    replacement = FakeEngine()
    open_uci = sf.ScoringEngine.popen_uci

    def launch(_):
        if engines:
            return nullcontext(replacement)
        engine = open_uci([sys.executable, "-u", "-c", stalled])
        engines.append(engine)
        return engine

    monkeypatch.setattr(sf.ScoringEngine, "popen_uci", launch)
    monkeypatch.setattr(sf, "SEARCH_TIMEOUT_SECONDS", 0.3)
    messages = []
    with ExitStack() as stack:
        _, pool, analyze = sf.start_engines(stack, Path("fake"), sf.Settings(workers=1),
                                            messages.append)
        row, _ = example()
        result, error = pool.submit(analyze, row).result(timeout=10)
        assert engines[0].returncode.result(timeout=3) is not None
    assert error is None and result["stockfish_status"] == "ok"
    assert "timed out" in messages[0] and "retrying row" in messages[0]
    assert [call[1] for call in replacement.calls] == [5] + [1] * 9


def test_repeated_worker_failure_flags_one_row_then_continues(monkeypatch):
    class BrokenEngine(FakeEngine):
        def analyse(self, board, limit, *, multipv, game):
            if multipv == 1:
                raise chess.engine.EngineTerminatedError("engine exited")
            return super().analyse(board, limit, multipv=multipv, game=game)

    workers = iter([BrokenEngine(), BrokenEngine(), FakeEngine()])
    monkeypatch.setattr(sf.ScoringEngine, "popen_uci", lambda _: nullcontext(next(workers)))
    messages = []
    with ExitStack() as stack:
        _, pool, analyze = sf.start_engines(stack, Path("fake"), sf.Settings(workers=1),
                                            messages.append)
        row, _ = example()
        result, error = pool.submit(analyze, row).result()
        assert result == {"stockfish_status": "failed"} and error == "engine exited"
        assert "retries exhausted" in messages[-1]
        result, error = pool.submit(analyze, row).result()
        assert result["stockfish_status"] == "ok" and error is None


@pytest.fixture
def terminal(monkeypatch):
    display = io.StringIO()
    advanced = Event()

    class TestBar(sf.tqdm):
        def __init__(self, **options):
            options.update(file=display, disable=False, dynamic_ncols=False, ncols=110,
                           ascii=True, mininterval=0)
            super().__init__(**options)

        def update(self, n=1):
            super().update(n)
            advanced.set()

    monkeypatch.setattr(sf, "tqdm", TestBar)
    return display, advanced


def test_live_progress_counts_finished_rows_and_keeps_source_order(tmp_path, monkeypatch, terminal):
    display, advanced = terminal
    train, _ = example()
    source = tmp_path / "sample.csv"
    with source.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(train))
        writer.writeheader()
        writer.writerows([
            dict(train, GameID="test", preassigned_data_split="test"),
            dict(train, GameID="slow"),
            dict(train, GameID="fast"),
        ])
    executable = tmp_path / "fake"
    executable.write_bytes(b"fixture")
    monkeypatch.setattr(chess.engine.SimpleEngine, "popen_uci", lambda _: nullcontext(FakeEngine()))

    def analyze(engine, row, settings):
        if row["GameID"] == "slow":
            # The second row must advance the bar while the first is still busy.
            assert advanced.wait(timeout=5)
        return {"stockfish_status": "ok"}

    monkeypatch.setattr(sf, "analyze_position", analyze)
    settings = sf.Settings(workers=2, pilot_positions=100)
    path = sf.run(source, executable, settings, tmp_path)
    progress = display.getvalue()
    assert "50.00%" in progress and "1/2" in progress
    assert "100.00%" in progress and "2/2" in progress
    assert "left, ETA " in progress and "/s " in progress
    with path.open(newline="") as stream:
        assert [row["GameID"] for row in csv.DictReader(stream)] == ["slow", "fast"]
    log, = (tmp_path / sf.LOG_DIR).glob("*__pilot/progress.log")
    text = log.read_text(encoding="utf-8")
    assert "2/2 rows (100.00%)" in text and "left, ETA " in text
    assert "\x1b" not in text


def test_estimated_local_finish_spans_multiple_days(monkeypatch):
    now = datetime(2026, 12, 12, 10, 15).timestamp()
    monkeypatch.setattr(sf.time, "time", lambda: now)
    assert sf.scoring_estimate(900_000, 2) == "5d 5h 0m left, ETA 2026-12-17 15:15"


@pytest.mark.parametrize("black", [False, True])
def test_distinct_moves_uniform_search_and_original_perspective(black):
    row, moves = example(black)
    original = row.copy()
    engine = FakeEngine()
    settings = sf.Settings()
    result = sf.analyze_position(engine, row, settings)
    assert row == original
    assert result["stockfish_status"] == "ok"
    assert [result[f"sf_top_move_{n}"] for n in range(1, 6)] == moves[:5]
    assert engine.calls[0][0].fen() == row["pre_fen"]
    assert engine.calls[0][1:3] == (5, 18)
    # Five discoveries, three additional Maia moves, and one played-only move.
    assert [call[0].peek().uci() for call in engine.calls[1:]] == moves[:9]
    assert len({call[3] for call in engine.calls}) == 10
    for board, multipv, depth, _ in engine.calls[1:]:
        assert (multipv, depth) == (1, 18)
        board.pop()
        assert board.fen() == row["pre_fen"]
    assert result["maia_score_value_1"] == result["sf_top_score_value_3"] == -42
    assert result["maia_score_value_6"] == result["played_score_value"] == -42
    assert result["played_score_type"] == "cp"
    assert result["sf_top_depth_1"] == 11
    assert result["maia_nodes_6"] == 456


@pytest.mark.parametrize("argument", ["--full", "--depth", "--help", "other.csv"])
def test_main_rejects_arguments_before_starting(monkeypatch, argument):
    monkeypatch.setattr(sf.sys, "argv", [sf.__file__, argument])
    monkeypatch.setattr(sf, "find_project_root", lambda: pytest.fail("Started a run"))
    with pytest.raises(SystemExit, match="No command-line arguments"):
        sf.main()


def test_main_uses_script_paths_and_resume_setting(tmp_path, monkeypatch):
    source = tmp_path / sf.MAIA_CSV
    source.parent.mkdir()
    source.touch()
    engine = tmp_path / "fixture.exe"
    engine.touch()
    monkeypatch.setattr(sf.sys, "argv", [sf.__file__])
    monkeypatch.setattr(sf, "find_project_root", lambda: tmp_path)
    monkeypatch.setattr(sf, "ENGINE_PATH", engine)
    monkeypatch.setenv("STOCKFISH_PATH", "ignored.exe")
    monkeypatch.setattr(sf, "RESUME_RUN", "saved_run")
    calls = []
    monkeypatch.setattr(sf, "run", lambda *args: calls.append(args))
    sf.main()
    assert calls == [(source, engine, sf.Settings(), tmp_path, "saved_run")]


@pytest.mark.parametrize("depth", [18, 12])
def test_search_depth_matches_csv_and_manifest(tmp_path, monkeypatch, depth):
    source = tmp_path / sf.MAIA_CSV
    source.parent.mkdir()
    row, _ = example()
    with source.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    executable = tmp_path / "fake"
    executable.write_bytes(b"fixture")
    engine = FakeEngine()
    monkeypatch.setattr(chess.engine.SimpleEngine, "popen_uci", lambda _: nullcontext(engine))

    settings = sf.Settings(workers=1, depth=depth, pilot_positions=1)
    sf.run(source, executable, settings, tmp_path)
    assert {(pv, limit) for _, pv, limit, _ in engine.calls} == {(5, depth), (1, depth)}
    with (source.parent / "games_with_maia_stockfish_pilot.csv").open(newline="") as stream:
        scored, = csv.DictReader(stream)
    assert (scored["sf_limit_type"], scored["sf_limit_value"]) == ("depth", str(depth))
    assert (scored["played_depth"], scored["played_nodes"]) == ("11", "456")
    path, = (tmp_path / sf.LOG_DIR).glob("*__pilot/manifest.json")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    assert manifest["identity"]["settings"]["depth"] == depth
    assert manifest["metadata"]["sf_limit_type"] == "depth"
    assert manifest["metadata"]["sf_limit_value"] == depth
    assert f"depth {depth} plies" in manifest["procedure"]


def test_played_move_overlaps_both_lists_and_preserves_signed_mate(monkeypatch):
    row, moves = example()
    row["MoveUCI"] = moves[2]
    board = chess.Board(row["pre_fen"])
    board.push_uci(row["MoveUCI"])
    row["FEN"] = board.fen()
    engine = FakeEngine()
    analyze = engine.analyse

    def mate_info(board, *args, **kwargs):
        lines = analyze(board, *args, **kwargs)
        if kwargs["multipv"] == 1:
            lines[0]["score"] = chess.engine.PovScore(chess.engine.Mate(3), board.turn)
        return lines

    monkeypatch.setattr(engine, "analyse", mate_info)
    result = sf.analyze_position(engine, row, sf.Settings())
    assert len(engine.calls) == 1 + 8
    assert result["played_score_type"] == "mate"
    assert result["played_score_value"] == result["maia_score_value_1"] == -3
    assert result["sf_top_score_value_3"] == -3


def test_interrupted_run_restores_order_and_reuses_completed_batches(tmp_path, monkeypatch,
                                                                    terminal):
    script = tmp_path / "scoring.py"
    script.write_text("RESUME_RUN = None\nDEPTH = 18\n", encoding="utf-8")
    monkeypatch.setattr(sf, "__file__", str(script))
    train, _ = example()
    test = dict(train, GameID="testgame", preassigned_data_split="test")
    missing = dict(train, GameID="missing", maia_status="missing_pre_fen",
                   pre_fen="", maia_move_count="0")
    bad = dict(train, GameID="bad", MoveUCI="e2e5")
    rows = [train, test, missing, bad]
    source = tmp_path / sf.MAIA_CSV
    assert source == tmp_path / "data" / "games_with_maia_95.csv"
    source.parent.mkdir()
    with source.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(train))
        writer.writeheader()
        writer.writerows(rows)
    executable = tmp_path / "fake"
    executable.write_bytes(b"fixture")
    engine = FakeEngine()
    monkeypatch.setattr(chess.engine.SimpleEngine, "popen_uci", lambda _: nullcontext(engine))
    settings = sf.Settings(workers=1, batch_size=1, pilot_positions=None)
    original = sf.analyze_position

    def interrupt_second(engine, row, settings):
        engine.interrupt = row["GameID"] == "testgame"
        return original(engine, row, settings)

    monkeypatch.setattr(sf, "analyze_position", interrupt_second)
    with pytest.raises(RuntimeError, match="interrupted"):
        sf.run(source, executable, settings, tmp_path)
    directory, = (tmp_path / sf.LOG_DIR).glob("*__full")
    assert (directory / "checkpoint.sqlite3").is_file()
    assert not (source.parent / sf.SCORED_CSV).exists()
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["script_sha256"] == sf.sha256_file(script)
    selector = f'RESUME_RUN = "{directory.name}"\n'
    script.write_text(selector + "DEPTH = 18\n", encoding="utf-8")
    assert manifest["script_sha256"] != sf.sha256_file(script)
    with pytest.raises(ValueError, match="differ"):
        sf.run(source, executable, replace(settings, depth=20), tmp_path, directory.name)
    script.write_text(selector + "DEPTH = 18\n# changed code\n", encoding="utf-8")
    with pytest.raises(ValueError, match="differ"):
        sf.run(source, executable, settings, tmp_path, directory.name)
    script.write_text(selector + "DEPTH = 18\n", encoding="utf-8")
    monkeypatch.setattr(sf, "analyze_position", original)
    engine.interrupt = False
    engine.calls.clear()
    display, _ = terminal
    display.seek(0)
    display.truncate()
    output = sf.run(source, executable, settings, tmp_path, directory.name)
    first_frame = display.getvalue().strip().split("\r")[0]
    assert "25.00%" in first_frame and "1/4" in first_frame and "estimating" in first_frame
    assert "4/4" in display.getvalue()
    assert output == source.parent / "games_with_maia_stockfish.csv"
    assert sum(call[1] == 5 for call in engine.calls) == 1
    with output.open(newline="") as stream:
        results = list(csv.DictReader(stream))
    assert [{key: result[key] for key in train} for result in results] == rows
    assert [result["stockfish_status"] for result in results] == [
        "ok", "ok", "missing_pre_fen", "failed",
    ]
    assert results[2]["played_score_value"] == results[3]["maia_score_value_1"] == ""
    report = directory / "report.json"
    assert json.loads(report.read_text())["status"] == "complete_with_failures"
    with pytest.raises(ValueError, match="unfinished"):
        sf.run(source, executable, settings, tmp_path, directory.name)


def test_pilot_rerun_replaces_only_the_pilot_csv_after_successful_export(tmp_path, monkeypatch):
    source = tmp_path / sf.MAIA_CSV
    source.parent.mkdir()
    first, _ = example()
    second, _ = example(black=True)
    with source.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(first))
        writer.writeheader()
        writer.writerows([first, second])
    original = source.read_bytes()
    executable = tmp_path / "fake"
    executable.write_bytes(b"fixture")
    engine = FakeEngine()
    monkeypatch.setattr(chess.engine.SimpleEngine, "popen_uci", lambda _: nullcontext(engine))
    full = sf.Settings(workers=1, pilot_positions=None)
    pilot = replace(full, pilot_positions=1)
    full_output = sf.run(source, executable, full, tmp_path)
    full_bytes = full_output.read_bytes()
    with full_output.open(newline="") as stream:
        assert len(list(csv.DictReader(stream))) == 2
    output = source.parent / "games_with_maia_stockfish_pilot.csv"
    previous = b"previous pilot"
    output.write_bytes(previous)

    def locked_csv(partial, destination):
        assert partial.parent == destination.parent == source.parent
        assert destination == output
        raise PermissionError("locked CSV")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", locked_csv)
        with pytest.raises(PermissionError, match="locked CSV"):
            sf.run(source, executable, pilot, tmp_path)
    assert output.read_bytes() == previous
    interrupted, = (tmp_path / sf.LOG_DIR).glob("*__pilot")
    engine.calls.clear()
    assert sf.run(source, executable, pilot, tmp_path, interrupted.name) == output
    assert not engine.calls
    assert set(source.parent.iterdir()) == {source, full_output, output}
    assert full_output.read_bytes() == full_bytes
    assert source.read_bytes() == original
    with output.open(newline="") as stream:
        assert [row["MoveUCI"] for row in csv.DictReader(stream)] == [first["MoveUCI"]]


@pytest.mark.parametrize("limit,stem", [
    (None, "games_with_maia_stockfish"),
    (100, "games_with_maia_stockfish_pilot"),
])
@pytest.mark.parametrize("suffix", [".csv", ".csv.partial"])
def test_cannot_overwrite_source_csv(tmp_path, suffix, limit, stem):
    source = tmp_path / sf.DATA_DIR / (stem + suffix)
    source.parent.mkdir()
    source.write_bytes(b"source")
    with pytest.raises(ValueError, match="source CSV"):
        sf.run(source, tmp_path / "fake", sf.Settings(pilot_positions=limit), tmp_path)
    assert source.read_bytes() == b"source"

"""Offline tests of archive handling and the move CSV consumed by the active pipeline."""

import csv
import hashlib
import io
import json
import logging
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

import chess.engine
import zstandard

from chess_complexity.data import lichess, pipeline


def pgn(site, moves="1. e4 { [%clk 0:02:59] } e5 2. Nf3 Nc6 *", **tags):
    headers = {
        "Site": f"https://lichess.org/{site}", "TimeControl": "180+0",
        "WhiteElo": "2200", "BlackElo": "2400", **tags,
    }
    return "".join(f'[{key} "{value}"]\n' for key, value in headers.items()) + f"\n{moves}\n\n"


class FakeEngine:
    """Fixed White scores at successive plies, regardless of the side to move."""

    id = {"name": "local fixture"}

    def __init__(self):
        self.calls = []

    def configure(self, options):
        self.options = options

    def analyse(self, board, limit, *, game, multipv):
        self.calls.append((board.ply(), limit.depth, multipv))
        value = [100, 70, 130, 160, 40][board.ply()] if limit.depth == 18 else 7
        score = chess.engine.PovScore(chess.engine.Cp(value), chess.WHITE)
        return [{"score": score, "time": 0.125 if board.ply() != 1 else 61}]


class LichessTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.engine = FakeEngine()
        self.uci = self.enterContext(patch.object(chess.engine.SimpleEngine, "popen_uci"))
        self.uci.return_value.__enter__.return_value = self.engine
        self.enterContext(redirect_stderr(io.StringIO()))
        self.console = self.enterContext(redirect_stdout(io.StringIO()))

    def report(self):
        return json.loads(next(self.root.rglob("report.json")).read_text(encoding="utf-8"))

    @patch.object(lichess.requests, "get")
    def test_run_file_uses_configured_inputs_filters_and_report(self, get):
        games = pgn("first", TimeControl="300+2", WhiteElo="1700") + pgn("second")
        (self.root / "games.pgn").write_text(games)
        with patch.multiple(
            lichess, SOURCE_URLS=[], LOCAL_SOURCE_FILES=["games.pgn"], LIMIT=1,
            DEFAULT_ALLOWED_TIME_CONTROL_MINUTES=None, DEFAULT_ALLOWED_INCREMENT_SECONDS=None,
            MIN_ELO=None, EXCLUDE_FIRST_FULL_MOVES=0, VARIATIONS=2, DEPTH_SWING_DEPTHS=[18, 6],
            find_project_root=lambda: self.root,
        ):
            output = lichess.process_lichess_stream([])

        get.assert_not_called()
        with output.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 4)
        self.assertEqual({row["GameID"] for row in rows}, {"https://lichess.org/first"})
        self.assertEqual(list(rows[0])[-4:], ["Eval_Var1", "Eval_Var2", "Eval_Depth6", "Eval_Depth18"])
        summary = next(self.root.rglob("processing_report.txt")).read_text(encoding="utf-8")
        self.assertRegex(summary, r"Games processed\s+1\b")
        self.assertIn(summary, self.console.getvalue())
        self.assertEqual(self.report()["counts"]["games"], 1)

    def test_archive_settings_and_command_line_overrides(self):
        urls = [
            f"https://database.lichess.org/standard/lichess_db_standard_rated_{month}.pgn.zst"
            for month in ("2026-01", "2026-02")
        ]
        with patch.multiple(lichess, SOURCE_URLS=urls, LOCAL_SOURCE_FILES=[], LIMIT=None):
            settings = lichess._arguments([])
            self.assertEqual(settings.month, ["2026-01", "2026-02"])
            self.assertIsNone(settings.limit)
            override = lichess._arguments(["--source", "local.pgn", "--limit", "3"])
            self.assertIsNone(override.month)
            self.assertEqual(override.source, ["local.pgn"])
            self.assertEqual(override.limit, 3)

    def test_invalid_file_settings_fail_before_engine_start(self):
        with patch.multiple(lichess, SOURCE_URLS=["invalid"], LOCAL_SOURCE_FILES=["games.pgn"]):
            with self.assertRaises(SystemExit):
                lichess._arguments([])
        with patch.multiple(lichess, SOURCE_URLS=["invalid"], LOCAL_SOURCE_FILES=[]):
            with self.assertRaises(SystemExit):
                lichess._arguments([])
        with patch.object(lichess, "OUTPUT_CSV", "../existing.csv"):
            with self.assertRaises(SystemExit):
                lichess._arguments(["--source", "games.pgn"])
        self.uci.assert_not_called()

    def test_stream_filters_before_counting_and_preserves_input_order(self):
        rejected = (
            pgn("increment", TimeControl="180+2") + pgn("base", TimeControl="300+0")
            + pgn("low", BlackElo="2199") + pgn("high", WhiteElo="2401")
            + pgn("missing", WhiteElo="?") + pgn("prior") + pgn("short", "1. e4 e5 *")
            + pgn("illegal", "1. e4 e5 2. Nf3 Nc6 3. e5 *")
        )
        (self.root / "prior.csv").write_text("GameID\nhttps://lichess.org/prior\n")
        (self.root / "a.pgn").write_text(rejected + pgn("first"))
        compressed = b"".join(zstandard.ZstdCompressor().compress(pgn(site).encode())
                              for site in ("first", "second", "extra"))
        (self.root / "b.pgn.zst").write_bytes(compressed)
        args = lichess._arguments([
            "--source", "a.pgn", "b.pgn.zst", "unneeded.pgn", "--skip-csv", "prior.csv",
            "--max-elo", "2400", "--exclude-first-full-moves", "1", "--workers", "2",
            "--limit", "2",
        ])
        with self.assertLogs("chess.pgn", level="ERROR"):
            output = lichess.run(args, self.root)
        data = pipeline.load_game_sample(output, games=2, random_sample=False, seed=1, chunk_rows=1)
        self.assertEqual(self.uci.call_count, 2)
        self.assertEqual(data.GameNum.tolist(), [1, 1, 2, 2])
        self.assertEqual(data.GameID.str.split("/").str[-1].tolist(), ["first"] * 2 + ["second"] * 2)
        self.assertEqual(data.MoveNumber.tolist(), [2] * 4)
        self.assertEqual(data.MoveUCI.tolist(), ["g1f3", "b8c6"] * 2)
        self.assertEqual(self.report()["counts"]["parse_errors"], 1)
        self.assertEqual(self.report()["counts"]["duplicates"], 2)
        self.assertEqual(self.report()["counts"]["too_short"], 1)

    def test_evaluations_loss_and_clock_round_trip_through_loader(self):
        (self.root / "test.pgn").write_text(pgn("example"))
        args = lichess._arguments([
            "--source", "test.pgn", "--exclude-first-full-moves", "0", "--limit", "all",
            "--extra-depths", "18", "6", "6", "--variations", "2",
        ])
        output = lichess.run(args, self.root)
        with output.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([row["Eval_Var1"] for row in rows], ["1.00", "0.70", "1.30", "1.60"])
        self.assertEqual([row["Eval"] for row in rows], ["0.70", "1.30", "1.60", "0.40"])
        self.assertEqual([float(row["CPL"]) for row in rows], [0.30, 0.60, 0, 0])
        self.assertEqual([row["Clock"] for row in rows], ["0:02:59", "", "", ""])
        self.assertEqual(rows[1]["Eval_Var2"], "")
        self.assertEqual(rows[1]["Eval_Depth6"], "0.07")
        self.assertEqual(rows[1]["Eval_Depth18"], "0.70")
        self.assertEqual(rows[1]["SearchTimeSec"], "0.125")
        self.assertEqual(self.engine.options, {"Threads": 1, "Hash": 256})
        self.assertEqual(self.engine.calls, [(0, 18, 2)] + [
            call for i in range(4) for call in ((i, 6, 1), (i + 1, 18, 2))
        ])
        report = self.report()
        self.assertEqual(report["status"], "complete")
        self.assertEqual(report["counts"]["clamped_plies"], 2)
        self.assertEqual(report["counts"]["over_budget_plies"], 1)
        data = pipeline.load_game_sample(output, games=1, random_sample=False, seed=1, chunk_rows=2)
        moves, summary = pipeline.reconstruct_pre_move_positions(data, use_clock=True)
        self.assertEqual(summary.rows, 3)
        self.assertEqual(moves.pre_fen.tolist(), data.FEN.tolist()[:-1])
        self.assertEqual(moves.own_pre_move_clock_seconds.iloc[1], 179)

    def test_missing_engine_result_leaves_failure_report_and_no_final_csv(self):
        (self.root / "test.pgn").write_text(pgn("example"))
        args = lichess._arguments(["--source", "test.pgn", "--exclude-first-full-moves", "0"])
        with patch.object(self.engine, "analyse", return_value=[]):
            with self.assertRaisesRegex(ValueError, "No engine score"):
                lichess.run(args, self.root)
        self.assertEqual(self.report()["status"], "failed")
        self.assertFalse(list(self.root.rglob("moves.csv")))
        self.uci.return_value.__exit__.assert_called_once()

    def test_default_opening_exclusion_and_mate_loss(self):
        opening = (
            "1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6 5. O-O Be7 "
            "6. Re1 b5 7. Bb3 d6 8. c3 O-O 9. h3 Na5 10. Bc2 c5"
        )
        source = self.root / "games.pgn"
        source.write_text(pgn("short", opening + " *") + pgn("ok", opening + " 11. d4 *"))
        args = lichess._arguments(["--source", "games.pgn", "--limit", "1"])
        scores = [
            [{"score": chess.engine.PovScore(chess.engine.Mate(3), chess.WHITE)}],
            [{"score": chess.engine.PovScore(chess.engine.Cp(20), chess.BLACK)}],
        ]
        with patch.object(self.engine, "analyse", side_effect=scores):
            output = lichess.run(args, self.root)
        with output.open(newline="") as stream:
            row, = csv.DictReader(stream)
        self.assertEqual(row["GameID"], "https://lichess.org/ok")
        self.assertEqual(row["MoveNumber"], "11")
        self.assertEqual(row["Eval_Var1"], "#3")
        self.assertEqual(row["Eval"], "-0.20")
        self.assertEqual(float(row["CPL"]), 100.17)
        self.assertEqual(self.report()["counts"]["too_short"], 1)

    def test_no_matches_does_not_publish_an_empty_csv(self):
        (self.root / "games.pgn").write_text(pgn("short"))
        args = lichess._arguments(["--source", "games.pgn"])
        with self.assertRaisesRegex(ValueError, "No games matched"):
            lichess.run(args, self.root)
        self.assertFalse(list(self.root.rglob("moves.csv")))
        self.assertFalse(self.engine.calls)

    def test_cli_rejects_bad_inputs_before_download_or_engine_start(self):
        for flags in ([], ["--month", "2026-13"], ["--month", "2026-01", "--limit", "0"],
                      ["--source", "x", "--max-elo", "1000"], ["--source", "x", "--depth", "0"]):
            with self.subTest(flags=flags), self.assertRaises(SystemExit):
                lichess._arguments(flags)
        self.uci.assert_not_called()

    @patch.object(lichess.requests, "get")
    def test_month_download_checks_digest_before_reuse(self, get):
        name = "lichess_db_standard_rated_2026-01.pgn.zst"
        payload = zstandard.ZstdCompressor().compress(pgn("first").encode())
        sums, archive = MagicMock(), MagicMock()
        sums.__enter__.return_value.text = f"{hashlib.sha256(payload).hexdigest()}  {name}\n"
        response = archive.__enter__.return_value
        response.headers = {}
        response.iter_content.side_effect = [[b"truncated"], [payload[:20], payload[20:]]]
        get.side_effect = [sums, archive, sums, archive]
        log = logging.getLogger(__name__)
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            lichess._archive("2026-01", self.root, log)
        self.assertFalse(list(self.root.iterdir()))
        path = lichess._archive("2026-01", self.root, log)
        self.assertEqual(path.read_bytes(), payload)
        self.assertEqual(lichess._archive("2026-01", self.root, log), path)
        self.assertEqual(get.call_count, 4)
        self.assertEqual(get.call_args.args[0], f"https://database.lichess.org/standard/{name}")
        self.assertTrue(get.call_args.kwargs["stream"])

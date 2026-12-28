"""Download Lichess games, filter them and evaluate the played moves with Stockfish."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import logging
import math
import os
import re
import shutil
import sys
import time
from collections import Counter, deque
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile

import chess
import chess.engine
import chess.pgn
import requests
import zstandard

# Allow the editor's Run File action to find the project package in a source checkout.
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from chess_complexity.paths import find_project_root, resolve_project_path
from chess_complexity.run_jobs import resources

# --- PIPELINE OVERVIEW ---
# 1. Read a local PGN or download and verify a compressed monthly archive.
# 2. Check the game headers before spending time parsing the moves.
# 3. Group eligible games into batches and assign them to Stockfish engines.
# 4. Evaluate the candidate moves, play the recorded move and measure the loss.
# 5. Write one CSV row per analyzed half-move and summarize the run.
#
# A PGN contains the game headers, moves and comments (including clock readings).
# A ply is one player's turn. One full move normally contains two plies.
# A FEN describes the position on the board at a particular point in the game.


# --- CONFIGURATION ---
# Choose ONE input list below, then run this file directly from the editor.
# The command-line options at the end of the script can override these settings.
#
# Each URL downloads a complete month of rated standard chess, even for LIMIT = 1.
# Uncomment the example only when you are ready to download that archive.
SOURCE_URLS = [
    # "https://database.lichess.org/standard/lichess_db_standard_rated_2026-01.pgn.zst",
]

# Local files are read in order. Relative paths start at the project root.
LOCAL_SOURCE_FILES = [
    # "data/sample.pgn",
    # "data/lichess/archives/lichess_db_standard_rated_2026-01.pgn.zst",
]

# Downloads are cached across runs. Each run gets a new timestamped folder
# under data/lichess/ for the CSV and results/new results/logs/lichess/ for logs.
# Use plain filenames for the CSV, report and log.
DOWNLOAD_DIR = "data/lichess/archives"
DOWNLOAD_CHUNK_SIZE = 8 * 1024 * 1024  # Bytes read at a time.
DOWNLOAD_TIMEOUT = (30, 300)          # Connection and read timeouts in seconds.
OUTPUT_CSV = "moves.csv"
REPORT_FILE = "processing_report.txt"
PROGRESS_LOG_FILE = "progress.log"

# --- PARALLEL PROCESSING ---
# Each worker starts one Stockfish process. Total CPU threads are approximately
# NUM_WORKERS * ENGINE_THREADS, and each process gets its own hash table.
NUM_WORKERS = 1
BATCH_SIZE = None       # Games held in memory at once. None uses 4 per worker.
LOG_EVERY_BATCHES = 1   # Write progress and estimated time remaining every N batches.

# LIMIT counts only games that pass all filters across all input files.
# Set it to None to continue to the end of the last file.
LIMIT = 120_000

# --- GAME FILTERS ---
# Lichess stores 3+0 as "180+0". Here the base is in minutes and the increment
# is in seconds. Use [3, 5] and [0, 2] for 3+0, 3+2, 5+0 and 5+2.
# Set either list to None to allow every value for that part of the clock.
DEFAULT_ALLOWED_TIME_CONTROL_MINUTES = [3]
DEFAULT_ALLOWED_INCREMENT_SECONDS = [0]

# Both players need a recorded rating. Bounds are inclusive and None leaves
# that end of the range open.
MIN_ELO = 2200
MAX_ELO = None

# Play through the opening to reach the correct board without analyzing it.
# With 10, scoring begins at White's 11th move. Use 0 to start at move 1.
EXCLUDE_FIRST_FULL_MOVES = 10

# To continue from a previous dataset, enable this and set the path to its CSV.
# A game is skipped when its Site header already appears in the GameID column.
SKIP_ALREADY_ANALYZED_GAMES = False
EXISTING_ANALYZED_CSV = None

# --- STOCKFISH SETTINGS ---
# Set ENGINE_PATH to your executable if Stockfish is outside the system PATH.
ENGINE_PATH = os.environ.get("STOCKFISH_PATH") or "stockfish"
ENGINE_THREADS = 1
ENGINE_HASH_MB = 256
DEPTH = 18             # Target search depth in plies.
MAX_MOVE_SECONDS = 60  # Time budget for each individual engine search.
VARIATIONS = 5         # Number of candidate moves to score with MultiPV.

# Optional extra searches measure how the best evaluation changes with depth.
# For example, [6, 10, 14, DEPTH] adds four Eval_Depth columns. A depth equal
# to DEPTH reuses the main search. An empty list avoids the extra work.
DEPTH_SWING_DEPTHS = []


# --- CSV OUTPUT ---
# GameNum is the sequence number in this run. GameID is the Lichess game URL.
# MoveNumber and Player identify a ply. MoveUCI records the move, e.g. e2e4.
# FEN, Eval, Clock and SearchTimeSec describe the position after the move.
# CPL measures the mover's loss in pawns, so 0.30 represents 30 centipawns.
# Eval_Var1 ... Eval_VarN rank candidates BEFORE the move, best for the mover first.
# Eval_DepthK gives the best score BEFORE the move at a requested depth K.
# All evaluation columns use White's perspective, including on Black's turn.
def build_fieldnames(variations, extra_depths):
    fields = [
        "GameNum", "GameID", "TimeControl", "WhiteElo", "BlackElo",
        "MoveNumber", "Player", "MoveUCI", "FEN", "Eval", "CPL", "Clock", "SearchTimeSec",
    ]
    fields.extend(f"Eval_Var{rank}" for rank in range(1, variations + 1))
    fields.extend(f"Eval_Depth{depth}" for depth in extra_depths)
    return fields


# --- DOWNLOAD AND REUSE MONTHLY ARCHIVES ---
DATABASE = "https://database.lichess.org/standard"


def _archive(month: str, cache: Path, log: logging.Logger) -> Path:
    """Only make a new archive visible after checking its published digest."""
    name = f"lichess_db_standard_rated_{month}.pgn.zst"
    target = cache / name
    if target.is_file():
        log.info("Reusing %s", target)
        return target

    with requests.get(f"{DATABASE}/sha256sums.txt", timeout=30) as response:
        response.raise_for_status()
        for line in response.text.splitlines():
            fields = line.split()
            if len(fields) == 2 and fields[1].lstrip("*") == name:
                expected = fields[0]
                break
        else:
            raise ValueError(f"No published Lichess checksum for {name}")

    cache.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    url = f"{DATABASE}/{name}"
    log.info("Downloading %s", url)
    headers = {"Accept-Encoding": "identity"}
    with requests.get(url, headers=headers, stream=True, timeout=DOWNLOAD_TIMEOUT) as response:
        response.raise_for_status()
        size = int(response.headers.get("Content-Length", 0))
        if size > shutil.disk_usage(cache).free:
            raise OSError(f"Insufficient space for {name} ({size} bytes)")
        # A partial download must never be picked up as a completed archive.
        output = NamedTemporaryFile(dir=cache, suffix=".part", delete=False)
        partial = Path(output.name)
        try:
            with output:
                for block in response.iter_content(chunk_size=DOWNLOAD_CHUNK_SIZE):
                    output.write(block)
                    digest.update(block)
                    if output.tell() % (1024**3) < len(block):
                        log.info("Downloaded %d MiB of %s", output.tell() // 1024**2, name)
            if digest.hexdigest() != expected:
                raise ValueError(f"SHA-256 mismatch for {name}")
            target.hardlink_to(partial)
        finally:
            partial.unlink()
    log.info("Verified %s SHA-256 %s", name, digest.hexdigest())
    return target


# --- GAME SELECTION ---
# Keep just the identifiers from the prior CSV in memory, even for large datasets.
def load_existing_game_ids(path: Path) -> set[str]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream)
        header = next(rows, [])
        if "GameID" not in header:
            raise ValueError(f"Missing GameID column in {path}")
        index = header.index("GameID")
        return {row[index] for row in rows if row}


def passes_game_filters(headers: chess.pgn.Headers, args: argparse.Namespace) -> bool:
    if headers.get("Variant", "Standard") != "Standard" or "FEN" in headers:
        return False
    if headers.get("Site", "").strip() in {"", "?"}:
        return False
    clock = re.fullmatch(r"(\d+)(?:\+(\d+))?", headers.get("TimeControl", ""))
    if not clock:
        return False
    if args.base_minutes and int(clock[1]) / 60 not in args.base_minutes:
        return False
    if args.increment_seconds and int(clock[2] or 0) not in args.increment_seconds:
        return False
    for key in ("WhiteElo", "BlackElo"):
        rating = headers.get(key, "")
        if not rating.isdecimal():
            return False
        if args.min_elo is not None and int(rating) < args.min_elo:
            return False
        if args.max_elo is not None and int(rating) > args.max_elo:
            return False
    return True


# --- STREAM GAMES FROM DISK ---
def stream_games(
    args: argparse.Namespace, root: Path, counts: Counter, log: logging.Logger,
) -> Iterator[tuple[int, chess.pgn.Game]]:
    seen = set()
    if args.skip_csv:
        seen = load_existing_game_ids(resolve_project_path(args.skip_csv, root))

    class SelectedGame(chess.pgn.GameBuilder):
        # Skip movetext parsing for the vast majority of archive games.
        def end_headers(self):
            headers = self.game.headers
            counts["scanned"] += 1
            if not passes_game_filters(headers, args):
                counts["filtered"] += 1
                return chess.pgn.SKIP
            if headers["Site"] in seen:
                counts["duplicates"] += 1
                return chess.pgn.SKIP

        def visit_move(self, board, move):
            if not move:
                self.game.errors.append(ValueError("Null move in a standard game"))
            super().visit_move(board, move)

    for source in args.month or args.source:
        # Open the next month only if the previous month did not fill LIMIT.
        if args.month:
            path = _archive(source, resolve_project_path(DOWNLOAD_DIR, root), log)
        else:
            path = resolve_project_path(source, root)
        log.info("Reading %s (%d bytes)", path, path.stat().st_size)

        # Stream compressed bytes directly into the PGN reader. This avoids
        # writing a second, much larger decompressed archive to disk.
        with ExitStack() as stack:
            binary = stack.enter_context(path.open("rb"))
            if path.suffix.lower() == ".zst":
                binary = stack.enter_context(zstandard.ZstdDecompressor().stream_reader(binary))
            stream = stack.enter_context(io.TextIOWrapper(binary, encoding="utf-8-sig"))
            while (game := chess.pgn.read_game(stream, Visitor=SelectedGame)) is not None:
                if game.errors:
                    counts["parse_errors"] += 1
                    continue
                if not game.variations:
                    # Includes both skipped headers and genuinely empty games.
                    continue
                # The game must contain at least one ply after the opening.
                if game.end().ply() <= 2 * args.exclude_first_full_moves:
                    counts["too_short"] += 1
                    continue
                seen.add(game.headers["Site"])
                counts["accepted"] += 1
                yield counts["accepted"], game
                if counts["accepted"] == args.limit:
                    return


# --- EVALUATION AND CLOCK HELPERS ---
def format_eval(score: chess.engine.PovScore) -> str:
    white = score.white()
    if white.is_mate():
        # python-chess distinguishes a delivered mate (#+0) from being mated (#-0).
        return f"#{white.mate()}" if white.mate() else str(white)
    return f"{white.score() / 100:.2f}"


def format_clock(seconds: float | None) -> str | None:
    if seconds is None:
        return None
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{seconds:02d}"


# --- PER-GAME STOCKFISH ANALYSIS ---
def analyze_single_game(
    engine: chess.engine.SimpleEngine, item: tuple[int, chess.pgn.Game], args: argparse.Namespace,
) -> tuple[list[dict], Counter]:
    number, game = item
    headers = game.headers
    board = game.board()
    rows = []
    stats = Counter()

    def search(depth: int, variations: int) -> list[chess.engine.InfoDict]:
        limit = chess.engine.Limit(depth=depth, time=args.max_move_seconds)
        lines = engine.analyse(board, limit, game=number, multipv=variations)
        if not lines or any("score" not in line for line in lines):
            raise ValueError(f"No engine score for {headers['Site']} at ply {board.ply()}")
        return lines

    before = None
    for node in game.mainline():
        move_number, mover = board.fullmove_number, board.turn
        if move_number <= args.exclude_first_full_moves:
            board.push(node.move)
            continue

        # --- STEP 1. Evaluate the available choices before the move ---
        # Search the first included position once. After that, the previous
        # ply's resulting position is exactly the current starting position.
        if before is None:
            before = search(args.depth, args.variations)
        best = before[0]["score"]
        row = {
            "GameNum": number,
            "GameID": headers["Site"],
            "TimeControl": headers["TimeControl"],
            "WhiteElo": headers["WhiteElo"],
            "BlackElo": headers["BlackElo"],
            "MoveNumber": move_number,
            "Player": "w" if mover else "b",
            "MoveUCI": node.move.uci(),
        }
        # When fewer than VARIATIONS moves are legal, the CSV writer leaves
        # the remaining candidate columns blank.
        for rank, line in enumerate(before, start=1):
            row[f"Eval_Var{rank}"] = format_eval(line["score"])
        for depth in args.extra_depths:
            score = best if depth == args.depth else search(depth, 1)[0]["score"]
            row[f"Eval_Depth{depth}"] = format_eval(score)

        # --- STEP 2. Play the recorded move and evaluate the resulting board ---
        board.push(node.move)
        after = search(args.depth, args.variations)
        played = after[0]["score"]
        elapsed = after[0].get("time")

        # --- STEP 3. Calculate centipawn loss from the mover's perspective ---
        # A change from +0.20 to +0.50 costs Black 0.30 pawns. Using the
        # mover's viewpoint for both scores handles the sign for either player.
        # Assign mates a numeric value for this subtraction only. Small score
        # improvements from search noise count as zero loss.
        before_cp = best.pov(mover).score(mate_score=10_000)
        after_cp = played.pov(mover).score(mate_score=10_000)
        loss = before_cp - after_cp
        if loss < 0:
            stats["clamped_plies"] += 1
            stats["negative_loss_cp"] += loss
        if elapsed is not None and elapsed > args.max_move_seconds:
            stats["over_budget_plies"] += 1

        # --- STEP 4. Save the move and carry its search into the next ply ---
        # The PGN clock is the mover's remaining time, including any increment.
        row["FEN"] = board.fen()
        row["Eval"] = format_eval(played)
        row["CPL"] = max(0, loss) / 100
        row["Clock"] = format_clock(node.clock())
        row["SearchTimeSec"] = round(elapsed, 3) if elapsed is not None else None
        rows.append(row)
        before = after
    return rows, stats


# --- PARALLEL BATCH PROCESSING ---
def process_game_batches(
    args: argparse.Namespace, root: Path, output: Path, report: dict, log: logging.Logger,
) -> None:
    counts = report["counts"]
    fields = build_fieldnames(args.variations, args.extra_depths)
    report["columns"] = fields
    with ExitStack() as stack:
        engines = deque()
        for _ in range(args.workers):
            engine = stack.enter_context(chess.engine.SimpleEngine.popen_uci(args.engine))
            engine.configure({"Threads": args.threads, "Hash": args.hash_mb})
            engines.append(engine)
        report["engine"] = engines[0].id

        # Each thread can borrow one engine. The pool has exactly as many
        # threads as engines, and deque operations at either end are thread-safe.
        def analyse(item):
            engine = engines.popleft()
            try:
                return analyze_single_game(engine, item, args)
            finally:
                engines.append(engine)

        pool = stack.enter_context(ThreadPoolExecutor(max_workers=args.workers))
        games = stack.enter_context(closing(stream_games(args, root, counts, log)))
        stream = stack.enter_context(output.open("x", encoding="utf-8", newline=""))
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        start = time.monotonic()
        # Limit the executor's input even on Python versions where map eagerly
        # submits everything. Only this thread writes, always in source order.
        while batch := list(islice(games, args.batch_size)):
            for rows, stats in pool.map(analyse, batch):
                writer.writerows(rows)
                counts.update(stats)
                counts["games"] += 1
                counts["plies"] += len(rows)
            stream.flush()
            counts["batches"] += 1
            if counts["batches"] % LOG_EVERY_BATCHES and counts["games"] != args.limit:
                continue
            pace = (time.monotonic() - start) / counts["games"]
            remaining = max(0, args.limit - counts["games"]) if args.limit else None
            log.info(
                "[Batch %d] Scanned %d games, scored %d games (%d plies), %.2fs/game, ETA %s",
                counts["batches"], counts["scanned"], counts["games"], counts["plies"], pace,
                f"{remaining * pace / 60:.1f} min" if remaining is not None else "unknown",
            )
    if not counts["games"]:
        raise ValueError("No games matched the filters and opening exclusion.")


# --- PROCESSING REPORT ---
# Keep the readable summary next to the detailed JSON settings and counts.
def write_processing_report(logs: Path, report: dict) -> None:
    settings = report["settings"]
    counts = report["counts"]
    sources = settings["month"] or settings["source"]
    summary = f"""
========================================
        LICHESS PROCESSING REPORT
========================================
Started (UTC)         {report['started_utc']}
Status                {report['status']}
Input                 {', '.join(sources)}
Output CSV            {report['output']}

--- PARAMETERS ---
Engine                {report.get('engine', {}).get('name', settings['engine'])}
Workers               {settings['workers']}
Threads per engine    {settings['threads']}
Hash per engine (MB)  {settings['hash_mb']}
Games per batch       {settings['batch_size']}
Game limit            {settings['limit'] or 'All'}
Base minutes          {settings['base_minutes'] or 'All'}
Increment seconds     {settings['increment_seconds'] or 'All'}
Minimum Elo           {settings['min_elo']}
Maximum Elo           {settings['max_elo']}
Opening moves skipped {settings['exclude_first_full_moves']}
Search depth          {settings['depth']}
Seconds per search    {settings['max_move_seconds']}
Candidate moves       {settings['variations']}
Extra depths          {settings['extra_depths']}

--- STATISTICS ---
Games scanned         {counts['scanned']:,}
Filtered by headers   {counts['filtered']:,}
Duplicate games       {counts['duplicates']:,}
Games too short       {counts['too_short']:,}
PGN errors            {counts['parse_errors']:,}
Games accepted        {counts['accepted']:,}
Games processed       {counts['games']:,}
Positions saved       {counts['plies']:,}
Losses set to zero    {counts['clamped_plies']:,}
Moves over budget     {counts['over_budget_plies']:,}
Batches completed     {counts['batches']:,}
Elapsed seconds       {report['elapsed_seconds']:.2f}
"""
    if "error" in report:
        summary += f"Error                 {report['error']}\n"
    with (logs / "report.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    with (logs / REPORT_FILE).open("x", encoding="utf-8") as stream:
        stream.write(summary)
    print(summary)


# --- MAIN WORKFLOW ---
def run(args: argparse.Namespace, root: Path) -> Path:
    """Keep unfinished CSVs separate and preserve run details on failure."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ")
    destination = root / "data/lichess" / stamp
    logs = root / "results/new results/logs/lichess" / stamp
    destination.mkdir(parents=True)
    logs.mkdir(parents=True)
    output = destination / OUTPUT_CSV
    partial = destination / f"{OUTPUT_CSV}.part"
    started = time.monotonic()
    report = {
        "started_utc": stamp,
        "settings": vars(args),
        "output": str(output),
        "counts": Counter(),
        "status": "failed",
        "resources": resources(root),
    }
    log = logging.Logger("lichess", level=logging.INFO)
    log.addHandler(logging.StreamHandler())
    progress = logging.FileHandler(logs / PROGRESS_LOG_FILE, mode="x", encoding="utf-8")
    with closing(progress) as handler:
        handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
        log.addHandler(handler)
        log.info("Run logs: %s", logs)
        try:
            process_game_batches(args, root, partial, report, log)
            partial.rename(output)
            report["status"] = "complete"
            log.info("Saved %s", output)
        except BaseException as exc:
            report["error"] = f"{type(exc).__name__}: {exc}"
            log.error("Aborted: %s", report["error"])
            raise
        finally:
            report["elapsed_seconds"] = round(time.monotonic() - started, 3)
            write_processing_report(logs, report)
    return output


# --- OPTIONAL COMMAND-LINE OVERRIDES ---
# Both ways of starting the script use the same settings and validation.
def _arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--month", nargs="+", metavar="YYYY-MM",
                         help="Download or reuse full monthly standard rated archives")
    sources.add_argument("--source", nargs="+", help="Local .pgn or .pgn.zst paths, in order")
    parser.add_argument("--limit", type=lambda n: None if n == "all" else int(n),
                        default=LIMIT, help="Maximum accepted games across sources, or 'all'")
    parser.add_argument("--skip-csv", help="Exclude GameIDs in this existing move CSV",
                        default=EXISTING_ANALYZED_CSV if SKIP_ALREADY_ANALYZED_GAMES else None)
    parser.add_argument("--base-minutes", type=int, nargs="*",
                        default=DEFAULT_ALLOWED_TIME_CONTROL_MINUTES,
                        help="Allowed base minutes, omit values for any")
    parser.add_argument("--increment-seconds", type=int, nargs="*",
                        default=DEFAULT_ALLOWED_INCREMENT_SECONDS,
                        help="Allowed increments, omit values for any")
    parser.add_argument("--min-elo", type=int, default=MIN_ELO, help="Minimum rating for both players")
    parser.add_argument("--max-elo", type=int, default=MAX_ELO, help="Maximum rating for both players")
    parser.add_argument("--exclude-first-full-moves", type=int, default=EXCLUDE_FIRST_FULL_MOVES,
                        help="Opening moves to play without scoring")
    parser.add_argument("--engine", default=ENGINE_PATH, help="Stockfish executable")
    parser.add_argument("--workers", type=int, default=NUM_WORKERS, help="Parallel game analyses")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="Games per batch")
    parser.add_argument("--threads", type=int, default=ENGINE_THREADS, help="Threads per engine")
    parser.add_argument("--hash-mb", type=int, default=ENGINE_HASH_MB, help="Hash memory per engine")
    parser.add_argument("--depth", type=int, default=DEPTH, help="Main search depth")
    parser.add_argument("--variations", type=int, default=VARIATIONS, help="MultiPV lines")
    parser.add_argument("--extra-depths", type=int, nargs="+", default=DEPTH_SWING_DEPTHS,
                        help="Additional pre-move evaluation depths")
    parser.add_argument("--max-move-seconds", type=float, default=MAX_MOVE_SECONDS,
                        help="Seconds per search")
    args = parser.parse_args(argv)

    # An explicit command-line source replaces the entire configured source list.
    if not args.month and not args.source:
        if bool(SOURCE_URLS) == bool(LOCAL_SOURCE_FILES):
            parser.error("Set either SOURCE_URLS or LOCAL_SOURCE_FILES, or pass --month or --source.")
        if LOCAL_SOURCE_FILES:
            args.source = [str(path) for path in LOCAL_SOURCE_FILES]
        else:
            args.month = []
            for url in SOURCE_URLS:
                prefix = f"{DATABASE}/lichess_db_standard_rated_"
                if not url.startswith(prefix) or not url.endswith(".pgn.zst"):
                    parser.error(f"Expected a standard rated Lichess archive URL, got {url!r}.")
                args.month.append(url.removeprefix(prefix).removesuffix(".pgn.zst"))

    if any(not re.fullmatch(r"[0-9]{4}-(0[1-9]|1[0-2])", m) for m in args.month or []):
        parser.error("Use YYYY-MM for each month.")
    if SKIP_ALREADY_ANALYZED_GAMES and not args.skip_csv:
        parser.error("Set EXISTING_ANALYZED_CSV to the prior move CSV or pass --skip-csv.")
    for filename in (OUTPUT_CSV, REPORT_FILE, PROGRESS_LOG_FILE):
        if not filename or Path(filename).name != filename or filename == "..":
            parser.error(f"Use a plain output filename, got {filename!r}.")
    if len({REPORT_FILE.casefold(), PROGRESS_LOG_FILE.casefold(), "report.json"}) != 3:
        parser.error("Use distinct filenames for the progress log, text report and report.json.")
    if args.batch_size is None:
        args.batch_size = 4 * args.workers
    for key in ("workers", "batch_size", "threads", "hash_mb", "depth", "variations"):
        value = getattr(args, key)
        if not isinstance(value, int) or value < 1:
            parser.error(f"{key} must be a positive integer.")
    if args.limit is not None and (not isinstance(args.limit, int) or args.limit < 1):
        parser.error("The game limit must be a positive integer or 'all'.")
    if LOG_EVERY_BATCHES < 1 or DOWNLOAD_CHUNK_SIZE < 1:
        parser.error("LOG_EVERY_BATCHES and DOWNLOAD_CHUNK_SIZE must be positive.")
    if any(n < 1 for n in (args.base_minutes or [])) or any(n < 1 for n in args.extra_depths):
        parser.error("Base minutes and extra depths must be positive.")
    if any(rating is not None and rating < 0 for rating in (args.min_elo, args.max_elo)):
        parser.error("Elo bounds must be non-negative.")
    if args.min_elo is not None and args.max_elo is not None and args.min_elo > args.max_elo:
        parser.error("Invalid Elo range.")
    if args.exclude_first_full_moves < 0 or any(i < 0 for i in args.increment_seconds or []):
        parser.error("Opening length and increments must be non-negative.")
    if not math.isfinite(args.max_move_seconds) or args.max_move_seconds <= 0:
        parser.error("The search time must be finite and positive.")
    args.extra_depths = sorted(set(args.extra_depths))
    return args


def process_lichess_stream(argv: list[str] | None = None) -> Path:
    settings = _arguments(argv)
    return run(settings, find_project_root())


if __name__ == "__main__":
    process_lichess_stream()

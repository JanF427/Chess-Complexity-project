"""Add Stockfish evaluations to games_with_maia_95.csv.

STOCKFISH SETTINGS AND SCORING
    Setup        Edit the configuration below and run this file without arguments.
                 PILOT_POSITIONS = None processes both saved splits in full.
                 For a pilot, set it to the number of eligible training rows.
    Engine       ENGINE_PATH points to the local Stockfish 18 executable.
                 The manifest records the resolved path and engine identity.
    Search       DEPTH sets one fixed depth of 18 plies (half-moves) for both stages.
                 A 120-second watchdog covers each search. If an engine hangs or
                 exits, discard the attempt, restart that worker and retry the row
                 once. A second failure leaves scores blank and the row flagged.
    Workers      Up to 32 rows run in parallel. Each worker uses one Stockfish
                 process with 1 thread and a 256 MiB hash table for a whole row.
                 It searches that row's candidates in sequence.
    Batches      All workers share a batch of 500 rows. The script saves the
                 completed batch in source order before starting the next one.
    Progress     The terminal shows rows processed, percentage, speed, time left
                 and the estimated local finish time for scoring. A resumed run
                 starts at the last verified checkpoint. CSV export follows scoring.
    Discovery    MultiPV 5 ranks up to five legal moves from pre_fen. Keep this
                 order even if the independent scores below rank them differently.
    Scoring      Combine those moves with all retained Maia moves and MoveUCI.
                 Play each distinct move once from pre_fen and run a fresh
                 MultiPV 1 search from the resulting position at the same depth.
                 Reuse that score in every matching slot.

The CSV and manifest record the actual engine version and SHA-256, thread count,
hash size, sf_limit_type (depth) and sf_limit_value (18 by default). The per-move
depth and nodes fields report what the engine achieved, when available.

CSV COLUMNS
Pilots write games_with_maia_stockfish_pilot.csv and full runs write
games_with_maia_stockfish.csv. Both have 399 columns for this input.
Column numbers start at 1. Each numbered group repeats in order for each N, starting
at 1. The input header determines the number of Maia slots (57 in this file).

PRESERVED from games_with_maia_95.csv (135 columns, unchanged)
    1-5      GameNum, GameID, TimeControl, WhiteElo, BlackElo
    6-9      MoveNumber, Player, MoveUCI, FEN
    10-14    Eval, CPL, Clock, SearchTimeSec, Eval_Var1
    15-17    pre_fen, ply_number, preassigned_data_split
    18-21    maia_status, maia_move_count, maia_retained_mass, maia_omitted_mass
    22-135   maia_move_N, maia_probability_N (N = 1 to 57)

MoveUCI is the actual move played. pre_fen is the position before that move
and FEN is the position after it. The script does not calculate a new CPL.

ADDED by this script (264 columns)
    136      stockfish_status (ok, missing_pre_fen or failed)
    137-364  Stockfish evaluation of maia_move_N (N = 1 to 57)
             maia_score_type_N, maia_score_value_N, maia_depth_N, maia_nodes_N
    365-389  Stockfish moves in MultiPV rank order (N = 1 to 5)
             sf_top_move_N, sf_top_score_type_N, sf_top_score_value_N,
             sf_top_depth_N, sf_top_nodes_N
    390-393  Stockfish evaluation of MoveUCI
             played_score_type, played_score_value, played_depth, played_nodes
    394-399  Engine identity and per-candidate search settings
             sf_engine_version, sf_engine_sha256, sf_limit_type, sf_limit_value,
             sf_threads, sf_hash_mb

Scores use the perspective of the player to move in pre_fen. The score type is
cp (signed centipawns) or mate (signed distance to mate). Unused slots and
unavailable values are blank.
"""

from __future__ import annotations

import asyncio
import csv
import hashlib
import io
import json
import os
import re
import sqlite3
import sys
import time
import zlib
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack, closing
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from itertools import islice
from pathlib import Path
from threading import Lock

import chess
import chess.engine
from tqdm import tqdm

# Allow the editor's Run Python File action to locate this project's package.
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from chess_complexity.paths import find_project_root, resolve_project_path
from chess_complexity.run_jobs import resources, run_lock, write_json


# --- CONFIGURATION ---
# Pilots add _pilot before the extension. Each mode replaces only its own CSV.
DATA_DIR = Path("data")
MAIA_CSV = DATA_DIR / "games_with_maia_95.csv"
SCORED_CSV = "games_with_maia_stockfish.csv"
LOG_DIR = "results/new results/logs/maia_stockfish"
ENGINE_PATH = Path.home() / "Desktop" / "Stockfish" / "stockfish-windows-x86-64-avx512icl.exe"

PILOT_POSITIONS = None  # Full run. Set to 100 for a 100-position training pilot.
NUM_WORKERS = 32        # Each worker handles one row at a time.
BATCH_SIZE = 500        # Total rows per checkpoint across all workers.

# To continue an interrupted run, set this to its log folder name in quotes.
# Keep all other settings unchanged. Set it back to None for a new run.
RESUME_RUN = "20261222_191047_090958Z__full"

# --- STOCKFISH SETTINGS ---
# Discovery chooses up to five moves. Its scores are never used as final scores.
# Every candidate, including the actual move, gets the same independent search.
DEPTH = 18  # Plies for both MultiPV 5 discovery and MultiPV 1 candidate scoring.
ENGINE_THREADS = 1
ENGINE_HASH_MB = 256  # Per worker.
TOP_MOVES = 5
SEARCH_TIMEOUT_SECONDS = 120  # Per engine call. Discard timed-out searches.
ROW_RETRIES = 1


@dataclass(frozen=True)
class Settings:
    depth: int = DEPTH
    threads: int = ENGINE_THREADS
    hash_mb: int = ENGINE_HASH_MB
    workers: int = NUM_WORKERS
    batch_size: int = BATCH_SIZE
    pilot_positions: int | None = PILOT_POSITIONS

    def __post_init__(self):
        for key, value in asdict(self).items():
            if key == "pilot_positions" and value is None:
                continue
            if type(value) is not int or value < 1:
                raise ValueError(f"{key} must be a positive integer.")


# --- CSV COLUMNS ---
# Every original field stays in its original position. A score has a signed
# value in centipawns or a signed mate distance, plus the achieved search effort.
SCORE_FIELDS = ("score_type", "score_value", "depth", "nodes")
ENGINE_FIELDS = (
    "sf_engine_version", "sf_engine_sha256", "sf_limit_type",
    "sf_limit_value", "sf_threads", "sf_hash_mb",
)


def build_fieldnames(original: list[str]) -> list[str]:
    required = {
        "GameID", "ply_number", "preassigned_data_split", "Player", "MoveUCI",
        "FEN", "pre_fen", "maia_status", "maia_move_count",
    }
    if missing := required.difference(original):
        raise ValueError(f"Missing handoff columns: {sorted(missing)}")
    # Infer the width from the header. Each row uses only its first maia_move_count slots.
    moves = {key for key in original if key.startswith("maia_move_") and key != "maia_move_count"}
    probabilities = {key for key in original if key.startswith("maia_probability_")}
    slots = range(1, len(moves) + 1)
    if (not moves or moves != {f"maia_move_{n}" for n in slots}
            or probabilities != {f"maia_probability_{n}" for n in slots}):
        raise ValueError("Expected contiguous, paired Maia move and probability columns.")

    fields = [*original, "stockfish_status"]
    for n in slots:
        fields.extend(f"maia_{field}_{n}" for field in SCORE_FIELDS)
    for n in range(1, TOP_MOVES + 1):
        fields.append(f"sf_top_move_{n}")
        fields.extend(f"sf_top_{field}_{n}" for field in SCORE_FIELDS)
    fields.extend(f"played_{field}" for field in SCORE_FIELDS)
    fields.extend(ENGINE_FIELDS)
    if len(fields) != len(set(fields)):
        raise ValueError("Duplicate columns or an already scored input CSV.")
    return fields


def selected_rows(reader: csv.DictReader, limit: int | None):
    """Keep the saved game split and row order, including missing context in a full run."""
    splits = {}
    accepted = 0
    for row in reader:
        if None in row or None in row.values():
            raise ValueError(f"Wrong column count on CSV line {reader.line_num}.")
        game, split = row["GameID"], row["preassigned_data_split"]
        if not game or split not in {"train", "test"} or splits.setdefault(game, split) != split:
            raise ValueError(f"Missing or conflicting game split on CSV line {reader.line_num}.")
        if limit is not None and (split != "train" or row["maia_status"] != "ok"):
            continue
        yield row
        accepted += 1
        if accepted == limit:
            return


# --- INDEPENDENT CANDIDATE SEARCH ---
def score_candidate(engine, board: chess.Board, move: str, settings: Settings) -> dict:
    # Start with exactly the supplied pre_fen for every move. The side to move
    # flips after push_uci, so remember who played the candidate first.
    mover = board.turn
    child = board.copy(stack=False)
    child.push_uci(move)

    # A new UCI game token resets Stockfish's search state between candidates.
    # Explicit multipv=1 returns a list containing the best reply's search info.
    lines = engine.analyse(
        child, chess.engine.Limit(depth=settings.depth),
        multipv=1, game=object(),
    )
    info = lines[0] if lines else {}
    if "score" in info:
        score = info["score"].pov(mover)
        if score.is_mate():
            kind, value = "mate", score.mate()
            if value == 0:
                # MateGiven and Mate(0) both return the integer zero.
                value = "+0" if score > chess.engine.Cp(0) else "-0"
        else:
            kind, value = "cp", score.score()
    elif child.is_checkmate():
        # Some engines return no search information when there is no legal reply.
        kind, value = "mate", "+0"
    elif child.is_stalemate():
        kind, value = "cp", 0
    else:
        raise ValueError(f"Stockfish returned no score for {move}.")

    return {
        "score_type": kind,
        "score_value": value,
        "depth": info.get("depth"),
        "nodes": info.get("nodes"),
    }


def analyze_position(engine, row: dict, settings: Settings) -> dict:
    """Return only the fields to append to one original CSV row."""
    if row["maia_status"] == "missing_pre_fen":
        return {"stockfish_status": "missing_pre_fen"}
    if row["maia_status"] != "ok":
        raise ValueError(f"Unexpected Maia status: {row['maia_status']}")

    board = chess.Board(row["pre_fen"])
    player = "w" if board.turn else "b"
    if not board.is_valid() or row["Player"] != player:
        raise ValueError("Invalid pre_fen or wrong player to move.")
    legal = {move.uci() for move in board.legal_moves}
    count = int(row["maia_move_count"])
    if not 1 <= count <= len(legal) or f"maia_move_{count}" not in row:
        raise ValueError("Invalid Maia candidate count.")
    maia = [row[f"maia_move_{n}"] for n in range(1, count + 1)]
    played = row["MoveUCI"]
    if not legal.issuperset([*maia, played]):
        raise ValueError("Illegal Maia or played move for pre_fen.")
    for n in range(1, count + 1):
        if not 0 <= float(row[f"maia_probability_{n}"]) <= 1:
            raise ValueError(f"Invalid probability in Maia slot {n}.")

    # --- STEP 1. Discover the best moves from the original position ---
    # Keep MultiPV's original rank even if the independent scores change order.
    lines = engine.analyse(
        board, chess.engine.Limit(depth=settings.depth),
        multipv=TOP_MOVES, game=object(),
    )
    top = [line["pv"][0].uci() for line in lines if line.get("pv")]
    if (len(top) != min(TOP_MOVES, len(legal)) or len(set(top)) != len(top)
            or not legal.issuperset(top)):
        raise ValueError("Incomplete, duplicated or illegal Stockfish discovery moves.")

    # --- STEP 2. Combine all three lists and score each distinct UCI once ---
    # Maia's 95% rule has already been applied. Do not truncate or renormalize it.
    unique = dict.fromkeys([*top, *maia, played])
    scores = {move: score_candidate(engine, board, move, settings) for move in unique}

    # --- STEP 3. Fill every matching slot from the same score ---
    # The played move is an observed outcome. Keep its fields separate from
    # the candidate features and do not compute new losses or classifications.
    result = {"stockfish_status": "ok"}
    for n, move in enumerate(maia, 1):
        for field, value in scores[move].items():
            result[f"maia_{field}_{n}"] = value
    for n, move in enumerate(top, 1):
        result[f"sf_top_move_{n}"] = move
        for field, value in scores[move].items():
            result[f"sf_top_{field}_{n}"] = value
    for field, value in scores[played].items():
        result[f"played_{field}"] = value
    return result


# --- PARALLEL ANALYSIS ---
# python-chess leaves depth-only searches unbounded by default. Limit the wait
# in the calling thread, keeping the depth-only UCI command unchanged.
class ScoringEngine(chess.engine.SimpleEngine):
    def analyse(self, board, limit, **kwargs):
        with self._not_shut_down():
            pending = asyncio.run_coroutine_threadsafe(
                self.protocol.analyse(board, limit, **kwargs), self.protocol.loop
            )
        # On timeout the worker closes the engine. Let python-chess finish the
        # pending command on disconnect instead of cancelling its result twice.
        return pending.result(timeout=SEARCH_TIMEOUT_SECONDS)


def start_engines(stack: ExitStack, executable: Path, settings: Settings, log=print):
    def launch(slot):
        # Close only this slot's process, even if it no longer responds to UCI.
        slot.close()
        engine = slot.enter_context(ScoringEngine.popen_uci(str(executable)))
        engine.configure({"Threads": settings.threads, "Hash": settings.hash_mb})
        return engine

    engines = deque()
    for _ in range(settings.workers):
        slot = stack.enter_context(ExitStack())
        engines.append((slot, launch(slot)))
    version = engines[0][1].id["name"]

    def analyze(row):
        slot, engine = engines.popleft()
        try:
            for attempt in range(ROW_RETRIES + 1):
                try:
                    return analyze_position(engine, row, settings), None
                except ValueError as exc:
                    return {"stockfish_status": "failed"}, str(exc)
                except (TimeoutError, chess.engine.EngineTerminatedError) as exc:
                    reason = (f"search timed out after {SEARCH_TIMEOUT_SECONDS}s"
                              if isinstance(exc, TimeoutError) else str(exc))
                    action = "retrying row" if attempt < ROW_RETRIES else "retries exhausted"
                    log(f"{row['GameID']} ply {row['ply_number']} attempt {attempt + 1}: "
                        f"{reason}, replacing engine, {action}.")
                    engine = launch(slot)
                    if engine.id["name"] != version:
                        raise RuntimeError("Replacement engine version changed.")
                    if attempt == ROW_RETRIES:
                        return {"stockfish_status": "failed"}, reason
        finally:
            engines.append((slot, engine))

    pool = stack.enter_context(ThreadPoolExecutor(max_workers=settings.workers))
    return version, pool, analyze


# --- BATCH CHECKPOINTS AND PROGRESS ---
def restore_batches(db, selected, batch_size):
    """Verify saved batches and advance the source before timing new work."""
    totals = Counter()
    index = 0
    saved = db.execute("SELECT id, counts, digest, payload FROM batches ORDER BY id")
    for batch_id, counts_json, digest, payload in saved:
        if batch_id != index or hashlib.sha256(payload).hexdigest() != digest:
            raise ValueError(f"Corrupt checkpoint in batch {index}.")
        previous = json.loads(counts_json)
        if previous["rows"] != sum(1 for _ in islice(selected, batch_size)):
            raise ValueError(f"Checkpoint row count mismatch in batch {index}.")
        totals.update(previous)
        index += 1
    return index, totals


def scoring_estimate(remaining, speed):
    """Display the projected finish in the machine's local time zone."""
    seconds = remaining / speed
    finish = datetime.fromtimestamp(time.time() + seconds)
    days, rest = divmod(int(seconds), 86400)
    left = f"{days}d {rest // 3600}h {rest // 60 % 60}m" if days else tqdm.format_interval(rest)
    return f"{left} left, ETA {finish:%Y-%m-%d %H:%M}"


def process_batches(reader, fields, settings, pool, analyze, metadata, db, log, total_rows):
    selected = selected_rows(reader, settings.pilot_positions)
    index, totals = restore_batches(db, selected, settings.batch_size)
    initial = done = totals["rows"]
    if index:
        log(f"Resuming after {index:,} verified batches ({initial:,} rows).")

    with tqdm(
        total=total_rows, initial=initial, unit="row", dynamic_ncols=True, disable=None,
        mininterval=0.5, miniters=1, postfix="estimating" if initial < total_rows else None,
        bar_format="{percentage:6.2f}%|{bar}| {n:,}/{total:,}{postfix}",
    ) as bar:
        started = time.monotonic()
        while batch := list(islice(selected, settings.batch_size)):
            # Show each completion immediately, even when an earlier row is slow.
            futures = {pool.submit(analyze, row): i for i, row in enumerate(batch)}
            results = [None] * len(batch)
            try:
                for future in as_completed(futures):
                    results[futures[future]] = future.result()
                    done += 1
                    speed = (done - initial) / max(time.monotonic() - started, 0.001)
                    estimate = scoring_estimate(total_rows - done, speed)
                    bar.set_postfix_str(f"{speed:.2f}/s {estimate}", refresh=False)
                    bar.update()
            except BaseException:
                for future in futures:
                    future.cancel()
                raise

            # Checkpoint in source order only after all workers finish this batch.
            counts = Counter(rows=len(batch))
            buffer = io.StringIO(newline="")
            writer = csv.DictWriter(buffer, fieldnames=fields)
            for row, (extra, error) in zip(batch, results, strict=True):
                counts[extra["stockfish_status"]] += 1
                if error:
                    log(f"Failed {row['GameID']} ply {row['ply_number']}: {error}")
                writer.writerow(row | extra | metadata)

            payload = zlib.compress(buffer.getvalue().encode("utf-8"), level=1)
            digest = hashlib.sha256(payload).hexdigest()
            with db:
                db.execute("INSERT INTO batches VALUES (?, ?, ?, ?)",
                           (index, json.dumps(counts), digest, payload))
            totals.update(counts)
            index += 1
            log(
                f"[Batch {index}] {done:,}/{total_rows:,} rows ({done / total_rows:.2%}), "
                f"{totals['ok']:,} scored, {totals['missing_pre_fen']:,} missing pre_fen, "
                f"{totals['failed']:,} failed, {speed:.2f} rows/s, {estimate}"
            )

    if done != total_rows:
        raise ValueError("Row count changed during analysis.")
    return totals


def export_csv(db, fields, output: Path):
    """Reassemble verified batches in source order without materializing the dataset."""
    header = io.StringIO(newline="")
    csv.writer(header).writerow(fields)
    partial = output.with_suffix(".csv.partial")
    with partial.open("wb") as stream:
        stream.write(header.getvalue().encode("utf-8"))
        batches = db.execute("SELECT id, digest, payload FROM batches ORDER BY id")
        for index, digest, payload in batches:
            if hashlib.sha256(payload).hexdigest() != digest:
                raise ValueError(f"Corrupt checkpoint in batch {index}.")
            stream.write(zlib.decompress(payload))
        stream.flush()
        os.fsync(stream.fileno())
    # Replace the previous CSV only after the new file is complete and closed.
    partial.replace(output)


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def scoring_code_sha256(path: Path) -> str:
    """Allow editing only the resume selector when continuing a saved run."""
    code = re.sub(rb"(?m)^RESUME_RUN[ \t]*=[^\r\n]*", b"RESUME_RUN = None",
                  path.read_bytes(), count=1)
    return hashlib.sha256(code).hexdigest()


# --- MAIN WORKFLOW ---
def run(source: Path, executable: Path, settings: Settings, root: Path,
        resume: str | None = None) -> Path:
    mode = "full" if settings.pilot_positions is None else "pilot"
    if Path(SCORED_CSV).name != SCORED_CSV or not SCORED_CSV.endswith(".csv"):
        raise ValueError("SCORED_CSV must be a plain CSV filename.")
    if resume is not None and (not resume or Path(resume).name != resume or resume == ".."):
        raise ValueError("Set RESUME_RUN to the log folder name only.")
    name = resume or datetime.now(UTC).strftime(f"%Y%m%d_%H%M%S_%fZ__{mode}")
    output = root / DATA_DIR / SCORED_CSV
    if mode == "pilot":
        output = output.with_stem(f"{output.stem}_pilot")
    logs = root / LOG_DIR / name
    manifest = logs / "manifest.json"
    report = logs / "report.json"

    with ExitStack() as stack:
        # Serialize scoring runs, including resumes, to protect in-progress exports.
        stack.enter_context(run_lock(logs.parent / "run.lock"))
        for path in (output, output.with_suffix(".csv.partial")):
            if path.exists() and path.samefile(source):
                raise ValueError("The source CSV cannot be the scored CSV or its partial file.")
        if resume:
            if not manifest.is_file() or report.exists():
                raise ValueError("Resume requires an existing, unfinished run.")
        else:
            logs.mkdir()
        output.parent.mkdir(parents=True, exist_ok=True)
        progress = stack.enter_context((logs / "progress.log").open("a", encoding="utf-8"))
        log_lock = Lock()

        def log(message):
            with log_lock:
                tqdm.write(message)
                sys.stdout.flush()
                print(datetime.now(UTC).isoformat(), message, file=progress, flush=True)

        log(f"Run {name} | {mode} | CSV {output} | logs {logs}")
        started = time.monotonic()
        try:
            stream = stack.enter_context(source.open(encoding="utf-8-sig", newline=""))
            reader = csv.DictReader(stream)
            fields = build_fieldnames(reader.fieldnames or [])

            # Count CSV records using the same split and eligibility rules as scoring.
            log("Counting selected rows for the progress bar...")
            total_rows = sum(1 for _ in selected_rows(reader, settings.pilot_positions))
            if not total_rows:
                raise ValueError("No rows matched the selected run mode.")
            stream.seek(0)
            reader = csv.DictReader(stream)
            log(f"Selected {total_rows:,} rows. Checking files and starting engines...")

            # Never mix results from a different file, engine, script or search budget.
            identity = {
                "source_sha256": sha256_file(source),
                "engine_sha256": sha256_file(executable),
                "scoring_code_sha256": scoring_code_sha256(Path(__file__)),
                "chess_version": chess.__version__,
                "settings": asdict(settings),
                "columns": fields,
            }
            if resume:
                previous = json.loads(manifest.read_text(encoding="utf-8"))
                if previous["identity"] != identity:
                    raise ValueError("Settings, code, engine or CSV differ from the checkpoint.")

            machine = resources(output.parent)
            log(f"Search watchdog {SEARCH_TIMEOUT_SECONDS}s, {ROW_RETRIES} retry per row.")
            version, pool, analyze = start_engines(stack, executable, settings, log)
            metadata = {
                "sf_engine_version": version,
                "sf_engine_sha256": identity["engine_sha256"],
                "sf_limit_type": "depth",
                "sf_limit_value": settings.depth,
                "sf_threads": settings.threads,
                "sf_hash_mb": settings.hash_mb,
            }
            if not resume:
                write_json(manifest, {
                    "identity": identity,
                    "script_sha256": sha256_file(Path(__file__)),
                    "input": str(source),
                    "engine": str(executable),
                    "metadata": metadata,
                    "resources": machine,
                    "recovery": {"search_timeout_seconds": SEARCH_TIMEOUT_SECONDS,
                                 "row_retries": ROW_RETRIES},
                    "procedure": (
                        f"Fixed depth {settings.depth} plies for both stages. "
                        f"MultiPV {TOP_MOVES} discovery from pre_fen. "
                        "Fresh MultiPV 1 search per distinct "
                        "child, scored from the original mover's perspective. Discovery rank "
                        "is preserved. Mate distances are signed and separate from centipawns."
                    ),
                })
            elif previous["metadata"] != metadata:
                raise ValueError("Stockfish identity differs from the original run.")

            db = stack.enter_context(closing(sqlite3.connect(logs / "checkpoint.sqlite3")))
            db.execute("CREATE TABLE IF NOT EXISTS batches (id INTEGER PRIMARY KEY, "
                       "counts TEXT NOT NULL, digest TEXT NOT NULL, payload BLOB NOT NULL)")
            totals = process_batches(
                reader, fields, settings, pool, analyze, metadata, db, log, total_rows
            )
            log("Scoring complete. Verifying the source and exporting the CSV...")
            if sha256_file(source) != identity["source_sha256"]:
                raise ValueError("Source CSV changed during analysis. Export stopped.")
            export_csv(db, fields, output)
            status = "complete_with_failures" if totals["failed"] else "complete"
            write_json(report, {
                "status": status, "counts": dict(totals), "output": str(output),
                "output_sha256": sha256_file(output),
                "session_seconds": round(time.monotonic() - started, 3),
            })
            log(f"{status}: {output} ({totals['failed']:,} failed rows)")
        except BaseException as exc:
            log(f"Stopped: {type(exc).__name__}: {exc}")
            raise
    return output


# --- RUN WITH THE CONFIGURATION ABOVE ---
def main():
    if len(sys.argv) > 1:
        raise SystemExit("No command-line arguments are allowed. Edit the script configuration.")
    root = find_project_root()
    source = resolve_project_path(MAIA_CSV, root)
    engine = resolve_project_path(ENGINE_PATH, root)
    if not source.is_file():
        raise SystemExit(f"Check MAIA_CSV. File not found at {source}.")
    if not engine.is_file():
        raise SystemExit(f"Check ENGINE_PATH. Stockfish not found at {engine}.")
    run(source, engine, Settings(), root, RESUME_RUN)


if __name__ == "__main__":
    main()

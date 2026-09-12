---
name: start-run
description: Start, restart, or check a supervised Chess Complexity extraction and model run on the local Windows workstation, with duplicate prevention, durable progress, and exact checkpoint handoff.
---

# Start a project run

Read PROJECT.md and PROJECT_LAYOUT.md and honor the user's existing approval,
population, features, split policy, and compute budget. This skill does not
authorize a long run by itself. Carry forward explicit approval from the session;
do not ask again for the same run. Keep the data, outputs, and launch records local.

## Preflight

- Inspect Git status, selected config, saved checkpoint metadata, and current process
  command lines. For checkpoint selection/compatibility, use the project checkpoint
  skill. Do not read large pickles just to locate a run.
- Identify and resolve an existing run before creating another. Inspect processes
  by executable, command line, creation time, and parent tree, not name or stale PID alone.
  An idle `.venv/Scripts/python.exe` can be a normal Windows redirector with a busy child.
  Do not kill it or infer argument loss from low CPU. Record actual controller PID
  from the job's `status.json` and inspect the tree before retrying.
- Validate config and proportionate tests first. A launcher probe is a short mechanical
  check, not a data pilot. Do not add a larger data pilot when the user declined one.

## Launch

Use the maintained `chess_complexity.run_jobs` module from the repository root.
Arguments are passed by Python's subprocess API; do not rebuild nested cmd/PowerShell
command strings or launch an independent "latest checkpoint" polling watcher.

When launcher code/environment changes, verify detachment, a heartbeat, child workers,
and completion across separate tool calls using:

```powershell
.venv/Scripts/python.exe -m chess_complexity.run_jobs start --config configs/smoke_m1_t04a.toml --mode probe --benchmark-minutes 1
```

Then start the authorized workload, setting worker count and budget from the request.
Example only (these numbers are not default authorization):

```powershell
.venv/Scripts/python.exe -m chess_complexity.run_jobs start --config configs/default.toml --extraction-workers 12 --benchmark-minutes 360
```

The controller snapshots config and resources, creates unique logs under
`results/new results/logs/run_jobs/`, holds an OS lock against another supervised run,
and owns a Windows Job that reaps descendants when the controller exits. The extractor
returns one completed immutable checkpoint directly to the benchmark. Existing compatible
checkpoints may be passed with `--checkpoint <exact-path>`; no extraction then runs.
`--mode extract` performs extraction only. The default mode continues into the benchmark.

Detached jobs need filesystem/process permissions that survive the tool invocation.
If the sandbox blocks the launch or child access, request the normal scoped escalation.
Do not retry using alternate shells to bypass a rejection. Preserve failed job logs.

## Verify and report

Read the returned directory's `launch.json`, `status.json`, `events.jsonl`, `stdout.log`,
and `stderr.log` across at least two later tool calls. Verify:

- Controller acknowledgement with an actual PID and current heartbeat.
- The expected mode, config snapshot, worker count, and job ownership.
- Advancing phase counts (CSV scan, selected rows, FEN validation, completed feature rows),
  not just process existence or cumulative CPU. Inspect child CPU deltas when needed.
- Exact checkpoint path appears only when extraction completes; benchmark records its
  family and comparison path. Extraction failure must prevent benchmark start.

Heartbeats prove the controller is responsive, not that feature computation is progressing.
`phase_eta_seconds` estimates only the current phase, not the entire job. Report the
completed/total rows, measured rate, and remaining phase estimate with that distinction.
Never infer completion or a valid comparison from a running process alone.

On failure or stale progress, inspect status, traceback, and the exact process tree before
retrying. Stop only confirmed task processes if authorized to restart. Never remove a live
lock; OS locks release automatically on exit and the persistent lock file is harmless.
If a controller dies abruptly, its last status can be stale: verify the PID's creation time
and command line before saying it is still running. Preserve prior results.

After launch, report the job directory and verification evidence. Follow-up monitoring must
use the app's automation capability when requested; a successful background start is not
a promise of future assistant notifications. On completion, verify checkpoint compatibility,
suite completion, exact game splits, all requested families, and saved-model reload before
reporting success. Publish only task-scoped source/tests/docs under the project Git workflow.

---
paths:
  - "app/pool.py"
  - "app/worker.py"
  - "app/*_pool.py"
  - "tests/test_worker.py"
  - "tests/test_*_pool.py"
---

# Worker pools

Each entry here was measured or negotiated, not defaulted.

**The aligner is loaded once and kept in a worker process.** Measured in the
image under emulation: model plus lexicon load about 10 s once (about 8 s
before `cmudict.dict` was merged in; peak RSS went from 1,255 MB to about
1,450 MB), then 0.02–0.7 s per clip. The CLI `mfa align_one` took 9.4 s cold
and 3.1 s with `--no_clean` for the same clip because it re-extracts the
model and recompiles the lexicon every call. The client polls for 45 s with a queue worker in front, so
the CLI path was never going to fit. It lives in a separate process because
Kaldi reports fatal errors with `abort()`.

The pool queues its own warm-up alignment on every start, so the model loads
while the server boots and again while a 503/504 goes out after a restart;
both probes report `warming` until that finishes.

Each call gets `ALIGN_TIMEOUT` (10 s) twice (#18): once to reach its turn,
which covers the warm-up and the calls ahead, and once to run. Running out of
the first answers `aligner_busy` and restarts nothing. Running out of the
second answers `alignment_timeout`, for `/analyze` and `/lexicon` alike. An
alignment stops itself just before that and restarts nothing (#40, in `.claude/rules/aligner.md`);
the pool restarts the worker only when a call doesn't answer in time, such
as a lexicon check that hangs. Before #18 one clock started at queueing, a reload under
emulation (about 11.5 s) outlasted it, and each request that arrived after a
restart killed the reload and started another: after one worker kill, 1
request per second failed 54 of 54 and a serial client 8 of 8 until traffic
stopped. A call can now take up to 20 s, inside the client's 30 s HTTP
timeout. A reload still running after `WARMUP_TIMEOUT` (60 s, about five
times the emulated reload) is restarted by the next call that gives up on it,
which answers `aligner_unavailable`; that keeps the self-healing a hung
reload got from any timeout before. The load has not been measured on native
amd64; the aligner's `ready` log line carries `load_s`, so the first native run
will show it.

**Calls queue in the API process, a call restarts only the pool it arrived
on, and `shutdown()` does not cancel queued futures.** A call waits for its
pool's warm-up, then for `_turn` (an `asyncio.Lock`), and only then submits,
so the executor holds the warm-up and at most one call. Don't move the queue
back into the executor (#18): `Future.cancel()` can't take back the calls it
has already moved into its two-slot call queue, so a call whose caller gave
up would still run with nothing timing it, and if it hung nothing would
restart the worker. The warm-up wait is shielded because a timeout would
otherwise cancel the shared warm-up future through `wrap_future`. A call whose
turn comes after its pool was replaced raises `AlignerUnavailable`, so every
call waiting on a lost worker fails together with one restart. Each handler
used to call `restart()`, so the second killed the worker the first had just
started; `_restart_if_current` compares the pool a call arrived on with the
current one. `cancel_futures=True` raced the kill. Measured on Python 3.12
with six calls queued in the executor, over 10 trials, 39 of 60 calls
surfaced as `asyncio.CancelledError`, which no handler maps to a status;
without the flag all 60 got `BrokenProcessPool`. Do not add the flag back.
The recognizer queues through the same `SerialPool`; what a cancelled call does is in `.claude/rules/recognition.md`.
`tests/test_worker.py` covers these rules without MFA by patching `_init`,
`_align`, and `_tokenize` to stand-ins that are importable from the spawned
worker, and by pointing `WARMUP_TRANSCRIPT` at a slow or hanging stand-in.
`_turn` binds to the first event loop that waits on it, so a pool can't be contended
across two `asyncio.run` calls; start a fresh pool per test.

**Praat runs in its own process pool, after alignment (#19).** parselmouth
holds the GIL for a whole analysis, so in a thread it stalled the event loop,
finished alignments went uncollected until `ALIGN_TIMEOUT` ran out, and each
false timeout restarted a healthy aligner. Measured under emulation on
November 5, 2026, with a 58.8 s clip: in a thread, `/health` took up to 3.5 s
during one request, and bursts of 3, 4, 6, 12, and 24 such clips each failed
all or most requests and restarted the aligner. In the pool `/health` peaked
at 6.5 ms and every request in those bursts succeeded with no restart. Pitch
and Formant objects can't be pickled (parselmouth 0.4.7), so the alignment
goes to the worker and the measured phones come back. Praat's binary files
round-trip the tracks exactly and would have kept Praat overlapping alignment,
but reading them back would put the API process on the GIL again, and the
overlap saved only the alignment time: one long clip took 3.6 to 3.7 s either
way. `tests/test_analyzer_pool.py` pins the property: the event loop's longest
gap during a 58.8 s pass stays under a quarter of the pass's in-process time
(natively 6 ms in the pool, 222 ms in a thread). A worker that dies breaks the
whole executor, so every call on it answers `analyzer_unavailable` and the
first restarts the pool, the aligner's rule; the aligner is untouched. There
is no timeout, because Praat's work is bounded by `MAX_DURATION` and hasn't
been seen to hang. A hung worker would keep its request and its slot until the
container restarts. `ANALYZER_WORKERS` sets burst throughput: 24 concurrent
long clips took up to 46.2 s with the default 2 and 28.9 s with 4, under
emulation with 10 CPUs. It defaults to 2, not the CPU count, because a
container reports the host's CPUs and each worker holds 125 to 165 MB. Each
worker runs a Praat pass in its initializer, and one warm-up task per worker
is what spawns them all at boot; a task alone could land on a worker that was
already warm and leave another cold (about 0.35 s on its first request).

**`/health` is liveness and `/ready` is readiness (#20).** `/health` used to be
200 whatever the aligner did: in #18's outage 61 of 68 samples said `warming`
with a 200 while every `/analyze` failed. It now answers 503 only when the
aligner or the analyzer is `stalled` (loading past `WARMUP_TIMEOUT`) or `down`
(a failed load or a dead worker); the recognizer is reported but never decides
(see `.claude/rules/recognition.md`), the states a pool leaves only when a call arrives and restarts it, so
a router that stopped sending traffic would leave it there. `warming` stays 200
so a normal reload can't get an instance replaced. The bound reuses
`WARMUP_TIMEOUT` because a call already restarts a reload past it, and
`_load_overdue` is the one check behind both: `/health` must never call a pool
stalled that no call would restart. `PoolState.live` holds that rule. A worker
that dies while idle breaks its executor within half a second, so `state` sees
it with no traffic. Nothing restarts it from inside the service, deliberately:
liveness hands it to the platform, whose restart backoff handles a crash loop
better than a loop in-process would. A boot whose load outlasts
`WARMUP_TIMEOUT` logs which pool didn't load and exits (uvicorn's code 3); both
pools' `shutdown()` kill their workers so a hung one can't keep the process
alive. On a single instance, a router that honors `/ready` turns a request
that would have waited out a reload into a router 503; the README says so.

**Exit codes are read without racing the executor (#20).** When a worker dies,
the executor's manager thread reaps it while terminating the pool, and a
`Process.exitcode` read in between gets ECHILD from `waitpid` and returns None.
In the image that dropped the exit code from the analyzer's restart line.
`_dead_workers` uses the process sentinel, which doesn't reap, and `_exit_code`
waits up to 0.1 s for the manager thread to store the code. `is_alive()` and
`join()` hit the same ECHILD, so don't swap either in. `shutdown()` clears
`_pool` before killing anything so a warm-up the service kills on purpose (a
`warmup_timeout` restart) isn't logged as a failed load. The Praat pool's line
can list `-15` for the siblings the executor stops itself.

## Reproducing a worker loss

To reproduce a worker loss in a running container (#18), kill the aligner process
with `docker exec <container> sh -c 'kill -9 <pid>'`: the image has no `kill` or
`pkill` binary. Find the pid by grepping each `/proc/<pid>/cmdline` for `spawn_main`,
skipping the scanning shell's own `$$`, whose command line contains that string too.
The Praat workers and the recognizer match as well. The aligner is the one with over 1 GB of `VmRSS` in
`/proc/<pid>/status`; a Praat worker holds about 150 MB. The recognizer maps `ctranslate2` in
`/proc/<pid>/maps` and not `libkaldi`; the aligner maps both. The restart line in
`docker logs` carries the exit code. To reproduce a hung reload (#20), restart
the aligner and `kill -STOP` the new process: `/health` reads `stalled` once
`WARMUP_TIMEOUT` has passed since the restart, and the next call restarts it
with `reason=warmup_timeout`.

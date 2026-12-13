# CLAUDE.md

Guidance for Claude Code working in this repository. `README.md` is the
user-facing document; this file covers why the code looks the way it does.

## What this is

A FastAPI service that scores a recording plus its transcript for pitch and
resonance, and reports how much of the transcript a recognizer heard, called
from a queued job in the Laravel app that consumes it. It
replaces that app's older in-repo service, which ignored the transcript.

The sibling `~/Web/personal/formantry` is a public acoustic-analysis service
that this repo copies code from (`converter.py`, the analyzer, the test
synthesizer). Nothing from this repo goes back the other way. Ever.

## Layout

Source is in `app/`, tests in `tests/`. Non-obvious parts:

- `app/reference/` is copied verbatim from the reference project; don't edit it.
- `app/normalizers/` is Whisper's English text normalizer, copied verbatim at the commit `NOTICE` names; don't edit it.
- `app/warmup.wav` is aligned at startup so the model loads before traffic.
- `app/pool.py` holds what the worker pools share: `WarmPool` (warm-up, restart, their log lines, and the probes' `state`) and `SerialPool` (one worker whose calls queue in the API process), which the aligner and the recognizer build on.
- `app/telemetry.py` is imported by the worker processes, so it stays standard library only; the Starlette middleware is in `app/request_log.py`.
- `dictionary/cmudict.dict` is generated (see `.claude/rules/dictionary.md`); `dictionary/LICENSE.cmudict` stays beside it; `dictionary/custom.dict` is hand-written and appended last.
- `LICENSE`, `NOTICE`, and `dictionary/LICENSE.cmudict` ship in the image; `tests/test_licenses.py` fails in the image if one is left out.
- `env.lock` and `requirements.lock` are generated from `env.yaml` and `requirements.txt` (see `.claude/rules/build.md`); edit the inputs, never the locks.
- `tests/textgrids.py` is used only to turn checked-in alignments into fixtures.
- `tests/test_aligner.py` and `tests/test_worker.py` run without MFA, over stand-ins.
- `tests/test_analyzer_pool.py` runs without MFA too, over real Praat and a stand-in.
- `tests/test_recognizer_pool.py` runs without the Whisper model over stand-ins, except one test that needs the model.
- `tests/test_speech_span.py` runs the real Silero model, which faster-whisper ships, so it needs no MFA.
- `spike/` holds scripts that aren't shipped: the timing script and the generators for the parity numbers, `cmudict.dict`, and the lockfiles.

## Decisions by area

Most of what looks odd here was measured or negotiated, not defaulted. Each
decision lives in a `.claude/rules/` file that loads when you open a file in
its area. Read the one that covers what you're changing before you change it,
even when you start from outside its paths:

- `.claude/rules/pools.md`: the worker processes, their clocks and restarts, the call queue, the Praat pool, the probes, exit codes, and reproducing a worker loss.
- `.claude/rules/aligner.md`: the dither reseed, the decode deadline, the speech span, the lexicon check, the accent fold, `speech_coverage`, and why there's no database or spaCy.
- `.claude/rules/measurement.md`: Praat's settings, the octave-low re-read and the speaker floor, the stats key, the score scale, and `resonance.balanced`.
- `.claude/rules/recognition.md`: the Whisper recognizer, `word_coverage`, cancellation through `SerialPool`, and why scores ignore `heard`.
- `.claude/rules/dictionary.md`: OOV handling, the generated `cmudict.dict`, the build-time merge, and the dictionary checks.
- `.claude/rules/api.md`: logging, the token check, input limits, the response and error contract, and the version policy.
- `.claude/rules/build.md`: the model downloads and the locked build.

These hold wherever the work is:

- The client reads `pitch`, `resonance`, `duration`, and `sample_count`, and branches on an error's `code` and `retryable`. Keep those names and shapes, keep anything new additive, and never rename or reuse a code.
- `app.__version__` is bumped by hand and stays in 0.x until launch; don't bump it unless asked.
- No log line carries request content: not the transcript or its words, what the recognizer heard, OOV words, the upload's filename, an error's `detail`, or the client IP.

## Reference data and licenses

**Reference data is AGPL-3.0.** `stats.json` and `weights.json` are copied
from Luna McNulty's reference project, which makes this repo a derivative
work. It is licensed AGPL-3.0 and its source must stay published. Do not
relicense, and keep `NOTICE` accurate. `NOTICE` credits the author without
naming or linking the project; leave it that way. The MFA acoustic model and
dictionary are CC BY 4.0 (MFA's code is MIT; their `LICENSE` files carry no
copyright line, so `NOTICE` names the creators from each release page's
citation), and the image's dictionary is a
modified copy of the release file, which CC BY requires `NOTICE` to say: when
the Dockerfile's merge changes, change that entry with it. `GET /`'s `source`
is the AGPL section 13 offer of source to network users. Whether section 13
reaches people who only use the client is unsettled (#23); the link is there
either way because it's cheap. It's a constant, not an env var: whoever must
point it elsewhere is running modified code and is editing the source anyway.

## Tests

```sh
.venv/bin/pytest            # unit tests, ~10 s; integration tests skip without MFA
docker buildx build --platform linux/amd64 --target test --load -t voice-metrics-api:test .
docker run --rm voice-metrics-api:test pytest -rs     # everything, including MFA
```

The `test` stage adds pytest and the test tree on top of the shipped image;
CI builds that stage and runs the suite in it.
The parity test in `tests/test_scoring.py` pins this port to the reference
implementation's numbers. Regenerate them with `spike/parity_expected.py` if
`tests/parity_data.py` changes, and only then.

Since #28, identical `/analyze` requests to one container return identical
bodies, so two images built after it can be compared byte for byte when
nothing between them should move a figure. An image from before #28 returns a
different draw on most requests. Against one of those, recompute `mean`,
`median`, and `stdev` from the same response's `include_phones=1` phones
(those with a resonance that aren't outliers) and check they match it.

A container started by hand from the image (load tests, the worker-loss reproduction in `.claude/rules/pools.md`)
exits with code 3 unless it gets `-e ALLOW_UNAUTHENTICATED=1` or `-e API_TOKEN=...`. Under
emulation, give it `-e RECOGNIZE_TIMEOUT=30` too if long clips need a `recognition` figure.

In the image ffmpeg lives in the conda environment, so a shell from `docker run --entrypoint sh`
has no `ffmpeg` on its PATH. Nor does `docker exec <container> python` find Python; use
`docker exec -w /app <container> /opt/conda/bin/python -c ...`. `docker run --rm -i <image> python -`
works too, but without `-i` it silently ignores a script on stdin. Sampling `/tmp` during a request with `docker exec <container> sh -c 'du -sk /tmp'`
in a loop takes about 100 ms a sample, so a request that finishes faster can be missed entirely.

To check that a new test fails against `main`, mount a checkout of `main`'s `app/` (a temporary git worktree)
over the test image's code: `docker run --rm --platform linux/amd64 -v <main checkout>/app:/app/app:ro voice-metrics-api:test pytest tests/test_integration.py -k <name>`.
The image's own tests and conftest still run, so only the service code is `main`'s.

`pytest.ini` already passes `-q`, so adding another hides the summary line.
A stand-in from a test module makes a spawned worker import that module
(pytest, numpy) on its first call, about 1 s under emulation and before the
stand-in's own timing starts, so warm the worker before timing anything.

Speech fixtures come from macOS `say`; see `tests/fixtures/README.md`. Synthetic
vowels come from formantry's source-filter model in `tests/conftest.py`.

## Building

```sh
python3 spike/lock.py   # after editing env.yaml or requirements.txt
docker buildx build --platform linux/amd64 --load -t voice-metrics-api .
```

amd64 only, for the reasons in the README.

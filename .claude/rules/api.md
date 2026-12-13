---
paths:
  - "app/main.py"
  - "app/__init__.py"
  - "app/request_log.py"
  - "app/telemetry.py"
  - "app/converter.py"
  - "tests/test_api.py"
  - "tests/test_integration.py"
  - "tests/test_converter.py"
  - "tests/conftest.py"
---

# API surface

Each entry here was measured or negotiated, not defaulted.

**Logs carry no request content (#20).** A transcript can include someone's
first name, so no line has the transcript or its words, what the recognizer
heard, OOV words (only their
count), the upload's filename, an error's `detail` (ffmpeg's stderr, kalpy's
message, validation input), or the client IP; the `code` names the error.
`test_no_log_line_carries_request_content` sends a name through each path. The
one gap is tracebacks: uvicorn's for an unhandled exception and `_recognition`'s
for an unexpected recognizer error (#44) carry the exception's message, though
the recognizer never gets the transcript. `configure_logging` sends uvicorn's own loggers through
the app's handler and disables `uvicorn.access`, because the request line
replaces it and a probe every few seconds would flood it; doing that in code
instead of a CMD flag keeps a local `uvicorn` run from logging each request
twice. Probes are logged only when they answer 503. The request ID reaches pool
lines through a contextvar and a record factory; lines from an executor's
thread (load results) show `-`. Starlette sends an unhandled 500 from its
outermost middleware, past `RequestLog`, so that response has no
`X-Request-ID`; its line names the exception class instead.

**A missing token refuses to start (#21).** `require_token` used to skip the
check whenever `API_TOKEN` was unset, so a deploy that forgot the secret served
`/analyze` and `/lexicon` to anyone. `_api_token` in `app/main.py` runs first
in `lifespan`, before either pool is created, and raises `ConfigError`
(uvicorn's exit code 3, within a second or two) unless exactly one of a
non-empty `API_TOKEN` and `ALLOW_UNAUTHENTICATED=1` is set. An empty token
counts as unset because `-e API_TOKEN=$MISSING_SECRET` expands to empty. Both
set refuses instead of picking one, and any other `ALLOW_UNAUTHENTICATED` value
refuses so `true` or `0` isn't guessed at. The startup line names the mode
(`auth=bearer` at INFO, `auth=off` at WARNING) and never the token.
`require_token` reads `app.state.api_token`, which only `lifespan` sets, so an
app whose lifespan never ran fails the request instead of passing it; don't
move the token back to a module global read at import, which the tests also
rely on (they `setenv` per test). The comparison is `compare_digest` on bytes:
on `str` it raises `TypeError` for non-ASCII, and Starlette decodes headers as
latin-1, so such a header would be a 500 instead of a 401. The `client`
fixture in `tests/test_api.py` runs with `ALLOW_UNAUTHENTICATED=1`;
`use_token` in `tests/conftest.py` switches a test, or the integration
fixture, to bearer.

**Input limits are enforced before the work they bound (#24).** FastAPI
parses the whole multipart body before any dependency runs, `require_token`
included, and Starlette spools file parts to disk past 1 MB with no size
limit. So `BodyLimit` caps the body at `MAX_BODY_BYTES` as it arrives: a
declared `Content-Length` over the cap is refused before anything is read, and
a chunked body once it passes. A check in the endpoint would come after the
disk was used, for callers without a token too. `UploadTooLargeError`
subclasses Starlette's `HTTPException` because FastAPI turns anything else
raised while it reads the body into a generic 400 ("There was an error
parsing the body"); it's the one exception in `ERRORS` that does, so don't
make it a plain `Exception`. ffmpeg gets `-t MAX_DURATION + 1`: it stops
reading a long upload, and the extra second keeps a too-long clip decoding
past `MAX_DURATION`, so `audio_s` on an `audio_too_long` line tops out near 61
instead of the clip's real length. Measured under emulation on November 7,
2026, #24's 4.4 MB, 2-hour silent WebM took 3.7 s on `main` with `/tmp`
peaking at 228 MB, and 0.12 s with about 4 MB with these limits; a 20 MB upload is
refused in 2 ms. `DECODE_TIMEOUT` (5 s) is a backstop: with `-t`, a 59 s clip
decodes in 85 to 130 ms, and 5 s keeps the decode plus alignment's 20 s
inside the client's 30 s HTTP timeout. `decode_timeout` is retryable because
a starved host can trip it too. `MAX_TRANSCRIPT_LENGTH` bounds a transcript's
size and refuses #24's 20,000-word one before anything runs, but it doesn't
bound alignment time. A repeated short word aligns slowly: against a 59 s
clip, 200 repeats of `it` aligned in 0.8 s, 250 in 6.9 s, and 333 ran past
`ALIGN_TIMEOUT` and restarted the worker, while 741 real words failed
(`alignment_failed`) in 1.6 s. Aligning five times (#53) moved the cliff a
little lower (`.claude/rules/aligner.md`, #40). That cliff sits inside the word count of an
honest 60 s read, so no length cap can remove it; the aligner's own deadline
(#40) is what bounds it.

## Response compatibility

The client reads `pitch.{mean,median,stdev,min,max}`,
`resonance.{mean,median,stdev}`, `duration`, and `sample_count`. Keep those
names and shapes. Anything new is additive. A 200 never carries a null in
`pitch`, `resonance`, or `formants` (#2): `/analyze` refuses a take with fewer
than `MIN_SCORED_PHONES` readings behind pitch or `resonance.balanced`, counted
from `score()`'s `readings`, which leave out the outliers `scored_phone_count`
keeps. The balanced readings are a subset of the other resonance figures'.

`/lexicon` returns `words[].{word,normalized,oovs,in_vocabulary}`. Nothing
reads it yet; treat it the same way once something does.

`/analyze`, `/lexicon`, `/health`, `/ready`, and `/` carry a top-level `version`, read
from `app.__version__` like the OpenAPI schema's (#16). Error bodies don't
carry it. It is bumped by hand, not stamped from the commit at build time,
because neither this service nor the client is live and a version that moves
with every commit is noise during development. It stays in 0.x until launch;
don't bump it before then unless asked. At launch it becomes 1.0.0, and from
then on the PR that makes a change also bumps it: major for a breaking change
to the response or error contract, minor for a new field, endpoint, or code or
for anything that can move a figure or a refusal for the same recording and
transcript (a dictionary-only change or a re-solved `env.lock` included),
patch for anything a caller can't observe. From 1.0.0, tag each bump `vX.Y.Z`
on the merged commit on main. Don't tag a 0.x version: every commit until the
next bump reports it, so the tag would mark only the first of them. Nothing
bumps or checks the version automatically: whether a change can move a score
is a judgment call, and the suite runs in an image without `.git`.

`/analyze`'s `recognition` is `{text, word_coverage, compared_words}`, or null
when the recognizer couldn't answer; `word_coverage` is null when every word is
OOV. A null means unmeasured. Treat its names and shapes like the client's
fields once something reads them.

Under `include_phones=1`, `words[].heard` is true or false once recognition
answered, and null when `recognition` is null or the word gave no token (a
filler like `um`). Each phone's `word_index` is its word's position in
`words`, not in the aligner's word list, which keeps unknown words.

`/analyze`'s `speech_span` is `{start, end}`, the padded slice the aligner
worked on, or null when Silero heard no speech and the whole clip was aligned
(#45). `duration` and `speech_coverage` stay on the whole clip so the client's
floor keeps its meaning.

`/health` and `/ready` return `{version, status, aligner, analyzer, recognizer}`
at 200 and 503. A probe's 503 is an answer, not an error, so it doesn't take the
error shape below. The client calls neither.

Every error body is `{detail, code, retryable}`, built from `ERRORS` and
`FRAMEWORK_ERROR_CODES` in `app/main.py` (#1). Callers branch on `code` and
`retryable`, so never rename or reuse a code, and keep `retryable: false` for
a verdict on the audio or transcript and nothing else. A new refusal gets its
own exception type and a row in `ERRORS`, not an `HTTPException`; the
contract test in `tests/test_api.py` pins both tables so a change there is
deliberate. Keep the validation 422's `detail` a list and don't move a
status: a client that predates `retryable` reads a 400 or 422 with a string
`detail` as a verdict on the recording and anything else as retryable, so a
new `retryable: false` code is a 400 or 422 too.
`FRAMEWORK_ERROR_CODES` is a literal map, not a lookup on `HTTPStatus`,
because Python 3.13 renamed some phrases (422 reads "Unprocessable Content")
and the image runs 3.12, while the local `.venv` may be newer. Don't assert
on standard-library text in unit tests; they can pass locally and fail in the
image.

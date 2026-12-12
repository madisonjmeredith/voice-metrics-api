---
paths:
  - "app/recognizer.py"
  - "app/recognizer_pool.py"
  - "app/transcript_match.py"
  - "app/pool.py"
  - "tests/test_recognizer_pool.py"
  - "tests/test_transcript_match.py"
  - "spike/recognition.py"
  - "spike/heard_scoring.py"
---

# Recognition

Each entry here was measured or negotiated, not defaulted.

**Recognition reports how much of the transcript was heard (#25).** Forced
alignment places every in-vocabulary word whatever the audio holds, so a fluent
read of other words aligned like a real one (#3: `hello.wav` against "Can you
hear me okay?" at 0.731 `speech_coverage`). Whisper tiny.en (faster-whisper,
int8) transcribes the clip in its own worker beside the alignment and Praat.
`recognition.word_coverage` is the share of the aligned words, `<unk>` left
out, that appear in order in what it heard: a longest common subsequence over
Whisper's English normalizer on both sides. Two adjacent tokens on one side
also match the one token they make together on the other (#56): the normalizer
turns a hyphen into a space, but Whisper writes some compounds closed
("superimposition," "reentry"), which cost a genuine read both halves.
Insertions cost nothing by design, so a stumble, a repeat, or a trailing
hallucination doesn't count against a genuine read; extra speech past the
transcript already lowers `speech_coverage`. The transcript side is normalized a run at a time between
`<unk>`s so a number can't join across one.

Measured with `spike/recognition.py` under emulation on November 7, 2026, over
58 genuine takes that get a 200 (the reference project's samples and the
client's takes) and 57 pairs of one take's audio with another's transcript:
tiny.en and base.en both put the lowest genuine read at 0.667 (a tongue twister
Whisper corrected toward "The quick...") and the next at 0.800, and the highest
mismatched pair at 0.500 (two near-identical greetings). base.en left 5 genuine
reads under 0.9 to tiny.en's 10 but takes about 1.8 times as long. Vosk small
left 29 under 0.9 and one at 0.208. Two takes that pass every floor read 0 on
all three: a near-silent one (-51 dB) and full-scale non-speech at 0.93
`speech_coverage`. 54 of the 57 mismatched pairs clear the client's 0.3
`speech_coverage` floor. Replayed through the built service, 114 of 115 figures
matched the spike exactly and one moved by 0.015. That isn't #28's dither:
`word_coverage` reads only the aligned words' labels, identical requests
return the same `recognition` (22 takes, four requests each, November 10,
2026), and the cause wasn't found. A hosted recognizer was
rejected because each take's audio and a transcript that often carries a first
name would leave the server. base.en is the upgrade if a real threshold turns
out tight.

Whisper never gets the transcript as a prompt, which would bias it toward
hearing it. Decoding is temperature 0 with no fallback loop, which bounds its
time, and `condition_on_previous_text=False`. The audio goes in as samples
(`read_samples` in `converter.py`) because faster-whisper 1.2.1 opens a path
with an `av.open()` argument PyAV 19 dropped.

**Decoding stays without timestamps (#56).** Without them faster-whisper 1.2.1
moves `seek` past the whole 30 s window, so when the model ends its text at a
pause between sentences the rest is never decoded. That cost 2 of 1,155 VCTK
clips (sentence files joined with 0.3 s of silence) their second sentence, and
2 of 12 two-sentence `say` clips joined with 2 s of silence (none with 1 s).
Measured December 10, 2026, under emulation with 2 threads, with
`spike/recognition.py`'s `+timestamps` candidate over 41 takes (the reference
project's 21 samples and 20 calibration takes): no take dropped a sentence
either way. Timestamps moved nine genuine reads by single mishearings in both
directions (four gained 10 words, five lost 9, the worst 3), and left the
lowest genuine read at 0.667 and the highest other-words pair at 0.250 (a
sample whose "other" transcript is the same poem reads 0.85 either way and was
left out). They cost 3% at the median on 5 to 15 s takes, 22% on 15 to 30 s
takes, where a second window gets decoded, and took the 58.8 s clip from 12.3
to 16.3 s. 120 `say` reads of the client's multi-sentence prompts dropped
nothing either way and took 6% longer with timestamps. The switch was gated on
no genuine read losing more than one word, and three did. Revisit if real takes
come back with a later sentence missing from `recognition.text`.

**Decoding stays at faster-whisper's default beam of 5 (#43).** Greedy decoding
(`beam_size=1`, `spike/recognition.py`'s `+greedy` candidate) was measured on
December 11, 2026, over #56's 41 takes. Under emulation with 2 threads it cut
the median 5 to 15 s take from 2.81 to 2.27 s, the median 15 to 30 s take from
5.07 to 2.83 s, and the 58.8 s clip from 11.6 to 7.0 s (14.6 to 9.2 s with the
aligner and Praat busy), but the 3.7 s clip only from 2.55 to 2.33 s, since the
encoder's padded 30 s window costs the same either way. Native arm64 had the
same shape: 0.171 to 0.161 s on the short clip, 14% at the median on 5 to 15 s
takes, 0.89 to 0.63 s on the long clip. Separation held: the lowest genuine read
went from 0.667 to 0.625 (one word) and the highest other-words pair stayed at
0.250. But greedy changed 12 genuine reads, 10 of them down, and six lost more
than one word (the worst 4 of 42), so it failed #56's gate. All but one of the
changes were on the reference project's samples; one of the 20 calibration takes
lost a word. Production's takes so far run 3 to 6 s, where greedy saves least.
Revisit if long takes become common or the recognizer's time starts to matter
there.

Rosetta has no AVX, so CTranslate2 runs about 15 times slower under emulation:
a 58.8 s clip took 13.9 s emulated (18 s with the aligner and Praat busy) and
0.93 s on native arm64. On Cloud Run (2 vCPU), production's request lines put
18 takes of 3.4 to 5.9 s at 540 to 1,113 ms to recognize, which was all but 67
to 106 ms of each warm request's total; long clips there are unmeasured.
`RECOGNIZE_TIMEOUT` is 10 s, used twice like `ALIGN_TIMEOUT`, so recognition's worst case sits inside
alignment's 20 s plus Praat. Under emulation a clip past about 35 s runs out the
clock and restarts the recognizer; `RECOGNIZE_TIMEOUT=30` gets the figure
locally (0.97 for the 58.8 s clip, 15.2 s end to end). `RECOGNIZER_THREADS`
defaults to 2, not the CPU count, for `ANALYZER_WORKERS`'s reason (`.claude/rules/pools.md`). The worker
holds 210 to 330 MB and loads in about 4 s.

When the recognizer is busy, times out, or has lost its worker, `/analyze`
still answers 200 with `recognition: null` and the request line names the
reason. Those strings live in `RECOGNITION_FAILURES`, apart from `ERRORS`:
they aren't refusals and get no error body, and the contract test keeps them
from colliding with an error code. Any other exception from the worker
answers 200 too (#44), with `recognition=recognition_failed
recognition_error=<class>` on the request line and an ERROR line carrying the
traceback.
The scores are already computed by then, and the client retries a bare 500
twice, so an error that repeats on the same audio left the take unscored. In
the response a bug looks like an outage; the ERROR line tells them apart. The
client treats a null `word_coverage` as passing its 0.75 prompt-match floor, so
a failed recognition lets the take past that floor.
`RECOGNITION_FAILED` is a constant, not a row in `RECOGNITION_FAILURES`, so
the table stays the three known reasons and the catch-all is its own clause.
The worker isn't restarted, since an ordinary exception leaves it alive. The
probes report `recognizer` but only the aligner and the
analyzer decide the verdict, so an advisory figure can't get an instance
replaced; the next call restarts a down recognizer. A recognizer that won't
load at boot exits like the other pools, since that's a broken image. Under
emulation a burst of six 58.8 s takes all answered 200 within 18.6 s with no
aligner restart and `/health` under 25 ms (their recognitions came back null).

`/analyze` cancels recognition whenever alignment fails or a refusal fires.
`SerialPool` runs each call's run half in a task under `asyncio.shield`, so a
caller cancelled mid-run leaves the call timed and holding the turn until the
worker is free, and one cancelled while queued gives up its turn without
reaching the worker. Without the shield the cancel released `_turn` and the
next call queued in the executor behind the abandoned one, which #18 rules
out. `retrieve` marks the abandoned run's exception seen because Python 3.14's
`shield` no longer does (3.12's does). Tests in `tests/test_worker.py` fail
without either.

MFA's `transcription.models` imports faster-whisper whenever it's installed,
so the aligner process maps CTranslate2 too. It costs nothing measurable: the
aligner held 1,350 MB with it and 1,360 MB without, and loaded as fast.

**Scores count every aligned word, heard or not (#42).** `compare` in
`app/transcript_match.py` marks which aligned words the recognizer heard
(`words[].heard` under `include_phones`), and scoring ignores the marks on
purpose. Each aligned word is normalized on its own and diffed against its
run's normalization, so a merged number (`twenty five` to `25`) belongs to
every word in it and a contraction's two tokens to one word. A word is heard
only when all its tokens matched, and LCS ties keep the earliest transcript
words. `spike/heard_scoring.py` tried two ways of using the marks over 41 takes
(the reference project's 21 samples and 20 client takes) under emulation on
November 11, 2026. Its partial reads cut the second half or the middle third of
a take's words out of its audio, and each one's truth is the cut audio aligned
with only the words it holds. Leaving the unheard words' phones out brought no
partial read closer: given the whole transcript, the aligner squeezes every
word into the audio there is, so the heard words sit over the wrong audio too
(on one take "friends" landed at 1.73 s and was said at 2.35 s). Aligning again
with only the heard words did help (median error with the middle third cut:
pitch 2.8 to 0.5 Hz, `balanced` 0.042 to 0.008). But it moved the 22 genuine
takes with a misheard word by a median 1.1 Hz and 0.010 of resonance median
(max 13.2 Hz), it would run recognition, a second alignment, and Praat one
after another, and the scores would then depend on the recognizer answering.
It wasn't worth that, because most partial reads never score (39 of 72 failed
alignment) and `word_coverage` separates the rest: partial reads that aligned
read 0.31 to 0.72, genuine reads 0.82 and up apart from a tongue twister at
0.67, and reads of another take's prompt 0 to 0.25. A floor on `word_coverage`
in the client is the fix. The spike's partial reads are synthetic cuts;
revisit with real partial takes that align and pass such a floor.

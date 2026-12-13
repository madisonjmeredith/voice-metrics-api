---
paths:
  - "app/aligner.py"
  - "app/worker.py"
  - "app/speech_span.py"
  - "tests/test_aligner.py"
  - "tests/test_speech_span.py"
  - "spike/align_spike.py"
  - "spike/frame_phase.py"
  - "spike/oov_coverage.py"
---

# Aligner

Each entry here was measured or negotiated, not defaulted.

**Each alignment reseeds Kaldi's dither (#28).** The model's `meta.json` sets
`dither` to 1, and Kaldi's `Dither()` seeds a `RandomState` per frame from
libc's global `rand()`. Because the worker outlives requests, each alignment
used to start wherever the last one left `rand()`. Replaying 22 takes (`hello.wav` and
the 21 sample recordings) four times each against `main`, 20 got at least two
different bodies and one pitch median moved by 6.2 Hz. kalpy exposes no seed,
but `libkaldi-base` imports `rand` and `rand_r` from libc, so
`LoadedAligner._utterance` calls libc's `srand` through ctypes right before
`generate_mfccs`. Seeding once at load wouldn't help, since every extraction
moves the state; anything else that extracts features needs the same reseed.
With it all 22 takes returned one body four times, and the figures fell
inside `main`'s spread (under emulation, November 10, 2026). The seed
reproduces neither a fresh process nor `mfa align_one`, because imports and
the model load call `rand()` first, so `hello.TextGrid` keeps its tolerance.
`dither = 0` was rejected because the model was trained with dither. On
`warmup.wav` it moved the features by 0.78 per coefficient on average, where a
different draw moves them by 0.70, and 2.7% of that clip's samples are exact
zeros that land on Kaldi's log floor without dither.
`test_features_do_not_depend_on_earlier_alignments` compares features, not
alignments, because a boundary moves only now and then. It fails if Kaldi
stops drawing from libc's `rand()`.

**The aligner stops a slow decode itself (#40).** A transcript that repeats
one short word a few hundred times gives the decoder a graph where nearly
every position scores the same, so a wide beam prunes almost nothing. Against
a 58.8 s clip under emulation (November 10, 2026), one pass over such a
transcript took 0.6–1.5 s at beam 10, 5–10 s at beam 40, and 12–22 s at beam
160. The clip's own words aligned at beam 10 in 0.07 s, and real words
repeated to 741 failed every beam in under 0.8 s. kalpy's `gmm_align_compiled`
runs a whole decode in C++, so the only way to stop one was to kill the
worker, which costs a reload. `LoadedAligner._align_utterance` runs the same steps by
hand, as Kaldi's `AlignUtteranceWrapper` does them (transition probabilities
on the compiled graph, `DecodableAmDiagGmmScaled`, `FasterDecoder`), but
`CHUNK_FRAMES` at a time. Between chunks it raises `AlignmentTimeout` once the
budget `AlignerPool.align` passes runs out: `ALIGN_TIMEOUT` less
`ALIGN_MARGIN` (0.5 s), so the worker answers before the pool's clock does.
The caller gets the same 504 `alignment_timeout`, and nothing restarts. At the
slowest rate measured (3.7 ms a frame), a chunk overshoots by about 0.1 s. An
alignment that needs between 9.5 and 10 s now gets the 504 instead of a 200;
genuine takes align in about a second at most, all five passes included (#53). Raising the pool's clock instead would
push the worst case past the client's 30 s. The beams run 10, 40, 160 on one
graph. The two `KalpyAligner`s this replaced ran 10 then 40, and 40 then 160,
and the second 40 repeated the first exactly. Per-frame likelihoods only fed
the CTM's `confidence`, which nothing reads, so they're left out. Replaying
the 22 takes through `/analyze` with `include_phones=1` returned the same
bodies byte for byte as before, every take aligning at beam 10; rerun that
replay if kalpy or the beams change. On a 58.8 s `say` clip, 333 repeats of
`it` and 2,000 of `a` now get the 504 at about 9.6 s from the same aligner
process. Before, the slow ones restarted it, and the next take waited 7.6 s
for the reload. 250 repeats of `it`, a 504 and a restart before, aligned in
7.4 s without the repeated pass. The five passes of #53 share the budget, which
moves the cliff a little lower. On another 58.8 s clip, `main` aligned 290
repeats of `it` in 6.7 s and gave 310 the 504. The branch aligned 250 in 4.6 s
and gave 270 the 504. Capping
`max_active` was tried: at 1,000 or 3,000, 333 repeats of `it` still failed
every beam, only faster, so it would turn the 504 into a 422 without aligning
anything.

**The aligner aligns only the speech span (#45).** MFA labels whatever audio
it gets, so low-level sound ahead of the read pulled the first word over it.
On `main`, `hello.wav` after 1 s of −40 dB noise (#45's clip shape) aligned
"hello" from 0.0, and its pitch median went from 177.2 to 200.3 Hz and
`balanced` from 0.553 to 0.896; over the span it reads 176.3 and 0.546.
`speech_span` in `app/speech_span.py` runs Silero VAD (the model faster-whisper
ships; onnxruntime was already locked), takes the first segment's start and
the last segment's end, and pads each by `SPAN_PAD` inside the clip.
`LoadedAligner.align` passes that slice to kalpy's `Segment`, so CMVN covers
the slice too, and `update_utterance_boundaries` puts the phones back on clip
time. Praat and the recognizer still get the whole file. A level threshold was
the alternative: "within 25 dB of the loudest frame" put the start 0.1–0.4 s
into the lead-in on six client takes with lead-ins near −40 dB, where Silero
put it at the speech. `MIN_SILENCE_MS` is 100, Silero's upstream default,
because faster-whisper's 2,000 runs the last segment to the end of any shorter
tail. `SPAN_PAD` was 0.2 s first and cut the start of a sentence-initial S on
one take, because Silero marks the onset at the vowel; at 0.3 s every replayed
take keeps at least 60 ms before its first phone. A bigger pad lets more
pre-speech sound back in, which #45's second clip had right up to the read.
When Silero hears nothing (silence, a tone, takes peaking under about −35 dB),
the whole clip is aligned as before and `speech_span` is None. Silero hears
only the first 0.26 s of `_glottal_source`'s 1.5 s vowel, so a held vowel or a
hum would be cut; every client prompt is a sentence, and the regression test
pads `hello.wav` instead. Under emulation on November 10, 2026, Silero took
0.2 s on a 58.8 s clip (0.69 s on a process's first call, which the warm-up
pays), that clip's `aligner_ms` went from 347 to 468, and the aligner's RSS
didn't grow (1,127–1,140 MB against `main`'s 1,174–1,177). Replaying the 21
reference samples and 20 of the client's takes, all answered 200 before and
after; the median pitch shift was 0.2 and 1.2 Hz (max 7.9), the median
`balanced` shift 0.007 and 0.009 (max 0.055), and identical requests still
returned identical bodies. Rerun that replay if `SPAN_PAD`, the VAD options, or
the faster-whisper or onnxruntime version changes.

**Each take is aligned five times, a fifth of a frame apart (#53).** Kaldi
lays its 10 ms frames from the start of the span `align` hands it, and
`update_utterance_boundaries` adds that start back, so every boundary sits on
a 10 ms grid anchored there. Silero's starts are multiples of its 32 ms window
from the clip's start, so a pause before the speech moves that grid against the
speech by a multiple of 2 ms. The features change with it: most boundaries
move by a frame, a few by 40 to 60 ms, and now and then a word's pronunciation
flips. With one reading per phone at its midpoint, a take's figures were one
draw out of five that nothing in the recording chose. `align` now decodes
`PHASES` passes over one compiled graph and one deadline, each starting
`frame_shift / PHASES` (32 samples) after the last. `pool_passes` gives each
transcript word the pronunciation most passes chose (a tie goes to the earliest
pass), averages the word's and its phones' starts and ends over those passes,
and keeps each pass's phone midpoint. `measure_phones` reads at every one and
averages them (below). Silence between words is left out of the pooled
alignment, so a pause in one pass doesn't keep that pass out. If the first pass
fails at every beam, `AlignmentError` is raised as before. A later pass that
fails is left out. `phase_starts` aims a thousandth of a sample past each start
because librosa truncates `offset * sr`.

`spike/frame_phase.py` scored the 41 takes with transcripts (the reference
project's 21 samples and the 20 calibration takes) under emulation on December
12, 2026. Each take came in five versions: re-encoded at 48 kHz, and behind
digital silence of 3 s, 3.0137 s, and 3 s plus one and two 48 kHz samples.

- Across a take's five versions, one pass spread `balanced` by a median of
  0.021 and at most 0.080, with 26 takes over 0.01. Five passes spread it by
  0.0043 and at most 0.041, with 9 over. The pitch median spread 1.1 Hz and at
  most 8.3 Hz with one pass, 0.7 Hz and at most 4.5 Hz with five.
- Behind 3 s of silence, which leaves the 16 kHz samples as they were, one pass
  moved `balanced` by a median of 0.0076 and at most 0.079. Five passes moved
  it by 0.0005 and at most 0.0063.
- The rest of the spread comes from the samples themselves. The sub-sample
  shifts change no frame's phase, yet moved one pass's `balanced` by up to
  0.080 and five passes' by up to 0.026, because a tiny change to the audio can
  still flip a pass.
- On the re-encodes, five passes moved `balanced` from where one pass put it by
  a median of 0.0063 and at most 0.058 (mean +0.002). The pitch median moved
  by 0.29 Hz and at most 5.1 Hz (mean −0.3 Hz).

A scratch version of the spike measured the alternatives:

- Pooling only the passes whose pronunciations all matched the first pass's
  left 6 takes over 0.01 behind 3 s of silence. The per-word majority left none.
  In 50 of 123 runs, some pass picked another pronunciation somewhere.
- Averaging the boundaries and reading once, at the averaged midpoint, spread
  `balanced` by a median of 0.0065, with 15 takes over 0.01.
- Ten passes 1 ms apart did no better than five.

The service was replayed against `main` under emulation, one container at a time,
over the 41 takes and a 58.8 s `say` clip:

- Every take answered 200 on both images, and identical requests returned
  identical bodies.
- `aligner_ms` (Silero included) went from a median of 135 ms to 360 ms: 61 to
  158 ms under 6 s, 271 to 712 ms over 15 s, and 1,124 ms at most.
- On the 58.8 s clip it went from 452–636 ms to 1,055–1,098 ms, but the
  request still took 12.5 s end to end, because recognition runs beside it and
  takes longer.
- Against `main`, `balanced` moved by a median of 0.0064 and at most 0.051, with
  7 takes over 0.01. The pitch median moved by 0.4 Hz and at most 5.1 Hz, and
  `speech_coverage` by at most 0.008. `word_coverage`, `heard`, and
  `phone_count` didn't change.

Rerun the spike if `PHASES`, `SPAN_PAD`, the acoustic model, kalpy, or the
beams change.

**The lexicon check runs in the aligner process.**
`POST /lexicon` calls `LoadedAligner.tokenize` through the pool, so its answer
is what an alignment would do by construction, and a change to `tokenize`
shows up there with no further work, as #10's accent fold did. The
alternative was measured in #7: MFA's `SimpleTokenizer` over a word set read
from the merged dictionary, in the API process. It matched the worker on 61 of
61 inputs at 3.7 µs per entry, but importing MFA took the API process from 144
MB to 341 MB RSS, 142 MB of that private, plus 25 MB for the words and 1.3 s at
startup. The queue wait it would have saved is usually small. Measured on
the built image under emulation, a three-word check takes 1.8 ms end to end
and 1,000 entries take 11 to 13 ms. With four clients looping `/analyze` the
median stayed near 3 ms, the 90th percentile was 254 to 317 ms, and the
slowest of 200 took 771 ms. That was before #53, which roughly tripled an
alignment's time, so the wait behind one has grown with it. The response shape is the same either way, so the
check can move in-process later without a caller noticing.
`AlignerPool.tokenize` shares `align`'s two clocks. Waiting never restarts
anything, so a check can't kill a reload or an alignment it was only waiting
behind. A check that itself runs past `ALIGN_TIMEOUT` restarts the worker and
answers `alignment_timeout`, because nothing else would restart a worker it
hung. A check that arrives as a reload begins waits out `ALIGN_TIMEOUT` and
gets `aligner_busy`, because under emulation the reload is about as long.
`Tokenized` in
`aligner.py` owns `in_vocabulary`: something left to align, by the test
`align` uses for `EmptyTranscriptError`, and nothing in `oovs`. `<unk>` and
`<eps>` read as in vocabulary because they are symbols in MFA's word table;
`/analyze`'s `oovs` has the same blind spot. The caps (1,000 entries of 200
characters) bound how long one check holds the worker. The slowest batch at
the caps measured so far is 1,000 entries of 100 one-letter accented chunks:
about 617 ms of tokenizer time under emulation, against about 220 ms before
the accent fold.

**`mfa align_one` needs no database.** Its code path (mirrored in
`aligner.py`) never opens MFA's SQLAlchemy session. Do not add `mfa server`
or PostgreSQL setup to the image.

**No spaCy.** The `english_us_arpa` v3.0.0 model declares `language: unknown`,
so MFA uses `SimpleTokenizer`. If the model is ever swapped for one that
declares English, MFA will try to load `en_core_web_sm` at request time.

**An accented word that is OOV aligns as its unaccented spelling.** None of
the merged dictionary's headwords has a non-ASCII character (#10).
`fold_accents` in `aligner.py` NFC-normalizes the transcript, then takes each
whitespace-delimited chunk that is not ASCII and has an OOV in it, strips its
combining marks, and keeps the stripped chunk only if nothing in it is OOV.
MFA's tokenizer then normalizes the rewritten transcript as before, so a
folded word gets exactly what its unaccented spelling gets: `coup d'état`
reaches the `d'etat` headword, where a fold on the already-split parts would
give `d' etat`. Do not move the fold after the split or into a copy of the
tokenizer's loop. An ASCII transcript returns before the tokenizer is called:
10.3 µs before and 10.5 µs after for a sentence under emulation, against 20.5
to 45.5 µs for one with five accented words. All-or-nothing per chunk keeps
`oovs` in the caller's spelling (`Łódź` would half-fold to `łodz`), at the
cost that `Zoë-Zorblax`, or two words run together around an em dash, stays
OOV whole when the other half is unknown. NFC comes first so a decomposed
spelling reaches an accented headword before any fold is tried. That makes an
accented entry in `custom.dict` the override for a wrong fold in either
Unicode form; checked on a copy of the dictionary with `rosé` appended, where
both forms tokenized as `rosé` and `José` still folded. Wrong folds are real:
of 76 loanwords and names ending in é or ée, 72 fold into vocabulary and 42
of those land on a headword with no pronunciation ending in EY (`rosé` on
`rose`, `exposé` on `expose`, `pâté` on `pate`); `résumé` is fine because
`resume` carries R EH1 Z AH0 M EY2. Decided in #10: fold them all and add an
entry only when a word matters, since the unaccented spelling typed today gets
the same pronunciation, and add no response field. `oovs` keeps the spelling
of anything still unknown, and `words` and `/lexicon`'s `normalized` show the
unaccented spelling of anything folded. A letter that is not a base plus a
mark (`ł`, `ø`, `đ`, `ß`, `æ`) does not fold and needs its own headword. A
lone combining mark normalizes to nothing instead of an OOV, and a fold inside
a bracketed annotation changes only the OOV string. Across the first-name
lists of the 60 faker 40.43.0 locales whose names are all Latin script, 13,308
of 21,374 distinct names were OOV before the fold and 12,036 after.
`tests/test_aligner.py` covers the rules over a stand-in tokenizer and runs
without MFA; its decomposed inputs are written as escapes because an editor
can normalize a literal combining character without a test noticing.

**A mismatched take is reported as `speech_coverage`, not judged.** When the
audio does not match the transcript, MFA puts the slack into `sil`/`sp`
instead of stretching a speech label, and `word_count` is only the
transcript's word count minus `len(oovs)`. The share of the clip under speech
phones does separate them: 0.78–0.82 for real reads, slow ones included,
against 0.02–0.22 for tones and looped clips in issue #3's measurements. The
service returns the number and the caller owns the floor, so it can be
re-tuned without a redeploy. An unknown word's `spn` span counts for up to a
second (below).
Since #45 the aligner can't stretch phones over a lead-in, which used to
inflate it; the denominator is still the whole clip. Speech-dense audio
with the wrong words still reads high (0.73); catching that
needs recognition, not alignment. `suspicious`, a flag for a phone over 0.8 s
or a word over 2 s, was removed in #17 because it caught none of #3's
mismatched takes. Of 39 later takes it flagged one that `speech_coverage`
already separates and one bad alignment, by 30 ms. Nothing detects a bad
alignment today.

**An unknown word counts toward `speech_coverage` for up to a second (#51).**
MFA aligns an OOV word as `<unk>` over one `spn` phone. While `spn` counted as
silence, a take with anything in `oovs` read as if the word weren't said, so
the client waived its 0.3 floor for every such take, and one unknown first
name waived it for the whole sentence. `spike/oov_coverage.py` compared ways of
counting `spn` on December 12, 2026, under emulation, over the reference
project's 21 samples, the 20 calibration takes, `hello.wav`, and eight `say`
clips. Against the same audio with every word known, 908 genuine reads with one
word, or two adjacent words, swapped for an unknown token read a median 0.048
low and up to 0.742 with `spn` left out (p90 0.140). Counted as speech, they
read within 0.009 at p90 (worst 0.062). Left out of both sides of the ratio,
they were off by a median 0.012 and up to 0.321. Five calibration takes whose
prompts have words the dictionary lacks, against a dictionary copy with
hand-written entries, read 0.043 to 0.185 low before and within 0.055 now
(0.007 on four of them), and four `say` sentences with an unknown name within
0.026.

Counting `spn` uncapped failed the spike's guard. An unknown word gives the
aligner somewhere to put audio the transcript doesn't match: `hello.wav`
looped to 7.8 s against "Can you hear me okay, zzyzxqua?" put 6.4 s under
`spn` and read 0.938 instead of 0.214 (0.664 with `spn` left out of both
sides), and other-words pairs with one word swapped rose by up to 0.611. Of
1,188 `spn` spans on genuine reads, 15 passed 1 s and the longest was 1.36 s
(a slow "heliotropism"), so `OOV_PHONE_CREDIT` counts each span up to 1 s.
That leaves genuine reads where the uncapped count put them (p90 0.009, worst
0.062), takes the looped clip to 0.250 and the other-words rise to 0.124, and
costs the heliotropism take 0.055. With two unknown words at the start the
looped clip still reads 0.328; speech with the wrong words is `recognition`'s
to catch, and tones stay at 0.017–0.091 however `spn` is counted. A take with
nothing in `oovs` reads exactly as before. A short greeting where the unknown
name is most of the clip never reaches the figure: all four `say` greetings
("Hi, Marisol.") with the name unknown were refused with `too_little_speech` or
`too_little_voicing`. The 50 genuine reads with every word known ran 0.51 to
0.95. Rerun the spike if the acoustic model, the beams, or `SPAN_PAD` changes.

`spike/oov_coverage.py` runs in the shipped image the way `spike/recognition.py`
does (repo at `/src`, data at `/data`, `PYTHONPATH=/src`) and takes 10 to 15
minutes under emulation over the 41-take set plus a few `say` clips. It
computes every candidate figure from the phones itself, so its `today` column
is the figure without the `spn` credit, not what `Alignment.speech_coverage`
returns now.

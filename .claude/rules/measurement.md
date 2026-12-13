---
paths:
  - "app/analyzer.py"
  - "app/analyzer_pool.py"
  - "app/measurement.py"
  - "app/scoring.py"
  - "tests/test_analyzer.py"
  - "tests/test_measurement.py"
  - "tests/test_scoring.py"
  - "tests/parity_data.py"
  - "spike/octave_floor.py"
  - "spike/parity_expected.py"
---

# Measurement and scoring

Each entry here was measured or negotiated, not defaulted.

**Formant ceiling is 5000 Hz, not formantry's 5500.** `stats.json` was built
with the reference project's Praat settings (`0 5 5000 0.025 50`), and the
z-scores only mean something against readings taken the same way.

**An octave-low pitch reading is re-read above a speaker-relative floor
(#46).** Praat's 75 Hz floor leaves room for the octave below a higher voice,
and Praat follows that octave for runs of frames. In #46, four phones read 88 to
92 Hz between neighbors near 180 to 230, and the clip's median came out 156.8
Hz against 225 to 229 Hz for the same speaker. `flag_outliers` kept them.
`spike/octave_floor.py` ran over 95 local takes (the 21 reference samples, the
20 calibration takes, and 54 client takes with enough voicing) on November 11,
2026. 46 of them had a run of 4 or more frames under 0.6 times their median,
almost all from higher voices; for a lower voice, the octave below is already
under 75 Hz. `speaker_floor` puts the floor at 0.6 times the median of the
first pass's voiced frames under the aligned speech phones (#52, below),
never under 75 Hz, and `AudioAnalyzer` runs a second pitch pass with that
floor when any first-pass frame reads under it.
The floor is tied to the median, not to 0.75 times the 25th
percentile, which is the usual two-pass rule: one take had 28% of its voiced
frames in low runs, and its 25th percentile landed inside them. Of 922 low
frames, the second pass put 497 back in range at 0.96 of the median (5th to
95th percentile 0.70 to 1.16) and found no voicing in 424, which fits creak;
those phones now carry no pitch on purpose. Only readings where either frame
behind Praat's linear read is low come from the second pass. A higher floor
shortens Praat's window, and on those 46 takes a full second pass unvoiced 620
of 20,821 in-range frames and moved another 510 by more than 3%. 0.6 is about
9 semitones under the median. A synthetic glide down to 0.625 of its start
kept its low end; a real dip deeper than that would be re-read. The second
pass adds about 20 ms natively on a 58.8 s clip (the formants take 210 ms),
and none runs for a voice whose median is under 125 Hz. The run was replayed
through `/analyze` on 85 takes: the 41 with transcripts, plus 44 client takes
using the recognizer's text as their transcript. Every take answered 200 on
both images. The 43 with no low reading under a phone returned identical
bodies. The other 42 had 80 low phones: 46 were re-read in range, 19 now read
no pitch, and 15 were hidden behind outlier flags either way. The pitch median
moved more than 2 Hz on 5 takes (−2.2 to +9.3 Hz). `flag_outliers` drops the
whole phone when any reading is an outlier, F0 included. So phones that an
octave-low F0 had flagged got their resonance back, and 12 more phones flipped
flags as the clip's mean and SD moved. `resonance.balanced` moved more than
0.01 on 14 takes, by at most 0.064. Rerun the spike and that replay if
`SPEAKER_FLOOR_RATIO` or the Praat version changes. No score reads
`stats.json`'s F0, so this doesn't touch the parity test.

**The speaker floor comes from the speech, not the whole clip (#52).** A
steady sound outside the speech is voiced in every frame, so when the floor
took every frame, a tone ahead of the read with more frames than the voice set
it (a 520 Hz tone put it near 312 Hz). Every real frame then read low, and the
second pass read the voice an octave up or found no voicing and refused the
take with `too_little_voicing`. `measure_phones` builds `AudioAnalyzer` from
the spans of the speech phones it reads, so the floor and the readings come
from the same phones; `speech=None` (the warm-up, `test_analyzer.py`) still
takes every frame. The low-frame mask and the second pass stay over the whole
sound. Phones, not `speech_span`, because the span keeps `SPAN_PAD` on each
side and every pause inside the read, and it is None when Silero hears
nothing. Replayed under emulation on November 30, 2026, over the 41 takes with
transcripts: 35 bodies matched `main`'s byte for byte, and the other 6 moved
only where voiced frames under silence between words nudged the floor by under
0.1 Hz (one pitch median by 0.2 Hz, no `balanced`). With 3 s of 520 Hz at 0.3
in front, `main` kept 27 within 5 Hz of the plain median, moved 5 (up to +265
Hz), and refused 9; the branch kept 40, and the 41st moved 5.5 Hz, as it does
behind 3 s of silence. With 8 s, `main` kept 11, moved 13, and refused 17; the
branch kept all 41. A tone right up against the read still moves `balanced`
through `SPAN_PAD` (`hello.wav`: 0.553 plain, 0.600 to 0.611 behind a tone,
0.550 to 0.560 behind silence of the same length), so the integration test
for #52 checks pitch only. Shifting a take later in the file with 3 s of
digital silence moved `balanced` by up to 0.079 (15 of 41 takes over 0.01),
against 0.004 at most for a re-encode alone. That was #53 (below).
`analyzer_pool._measure` stays a one-line wrapper over `measure_phones`
because spikes and `tests/test_api.py` import it.

**A phone's reading is the average of its passes' midpoint readings (#53).**
The aligner pools five passes a fifth of a frame apart (`.claude/rules/aligner.md`),
and a phone carries the midpoint each of its passes gave it. `measure_phones`
reads F0 to F3 at every one and averages them. A value stands only when more
than half the readings have one, so a phone unvoiced in three of five passes
reads no pitch, as one pass would have. Every reading is still a midpoint
reading, which is what `stats.json` describes. Averaging the boundaries and
reading once at the averaged midpoint was the other way to pool. Over the 41
takes in five versions each, it left `balanced` spreading a median of 0.0065
per take, against 0.0043 for averaged readings. A phone from a single alignment
(test stand-ins, `tests/textgrids.py`) has no pass midpoints, so its
`midpoints` is just its own and it is read once.

**The aligned phone label is the stats key.** The reference looked up the
cmudict pronunciation by index within the word, which drifts on pronunciation
variants. The aligner already chose a pronunciation; use it.

**The score scale is the reference project's.** 0.5 is the pooled population
mean, not the midpoint between two reference groups as in the client's old
service. The client's resonance target will need re-tuning against real data.
This is a known follow-up, not a bug.

**`resonance.balanced` is the figure that holds across transcripts (#6).**
`mean` and `median` weight every scored phone once, so they follow the
transcript's phone mix as well as the voice. `balanced` averages per-label
means over vowels and sonorants only. Measured over 23 voices (the reference
project's 21 sample recordings and two of the client's speakers), each voice's
per-label profile swapped into 55 transcripts, within-voice SD over
between-voice SD was 0.310 for `median`, 0.311 duration-weighted, 0.252 for
`mean`, 0.227 counting each label once, and 0.180 for `balanced`. Obstruents
carry the largest shared per-label offsets (SH −0.30, HH +0.18) because their
midpoint formants aren't resonance. Comparing against a speaker at 0.5 on
every phone is a no-op, since that speaker pools to 0.5 on any transcript. The
working version is a per-label offset table fitted to real voices; it took
`balanced` to 0.169 and was left out because it would be a committed fit to
23 voices that needs refitting whenever alignment or measurement shifts.
`too_little_speech` counts `readings["balanced"]`, a subset of the resonance
readings; the fewest any of the client's 40 takes had was 5. Its values spread
wider across voices than `median`'s, so a target tuned on `median` does not
carry over.

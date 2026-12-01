---
paths:
  - "dictionary/**"
  - "tests/test_dictionary.py"
  - "spike/cmudict_gap.py"
  - "Dockerfile"
---

# Dictionary

Each entry here was measured or negotiated, not defaulted.

**Out-of-vocabulary words are reported, not guessed.** G2P would mutate the
shared lexicon per request and its thread-safety is unverified. `oovs` in
the response tells the client which words went unscored. A word worth
supporting gets an entry in `dictionary/custom.dict`. The only
`english_us_arpa` G2P model in the `mfa-models` releases (v2.0.0a) was
measured in #9: none of its three guesses for `niamh` or `siobhan` matched a
CMUdict pronunciation, and 44 words took 67 s under emulation.

**CMUdict's missing words are a committed, generated file.** For the 66,015
headwords the two share, the release dictionary carries a CMUdict
pronunciation verbatim 96.9% of the time, and it lacks another 60,037 CMUdict
headwords outright. `dictionary/cmudict.dict` is the ones that are
purely alphabetic, taken from CMUdict at the commit pinned in
`spike/cmudict_gap.py`. It is committed instead of fetched at build so the
format checks cover every line without Docker and the build gains no network
dependency. Alphabetic only because the tokenizer already splits clitics and
compounds: of the 5,353 missing headwords with an apostrophe, hyphen, or
period, 89 stay OOV once the alphabetic entries are in. Do not edit the file
by hand. Rerun the script when the pinned commit or the release dictionary
changes, and only then. CMUdict is BSD 2-clause and its first clause deems the
file's contents source code, so `dictionary/LICENSE.cmudict` and the `NOTICE`
entry stay with the entries. CMUdict is ASCII-only, so an accented spelling is
known only through the accent fold in `.claude/rules/aligner.md`, and names CMUdict lacks are still OOV.

**Extra words are merged into the dictionary at build time.** The release
asset is saved as `english_us_arpa.base.dict` and the Dockerfile appends
`dictionary/cmudict.dict` and then `dictionary/custom.dict` to it to produce
`english_us_arpa.dict`, the one path `worker.py` loads. kalpy's
`load_pronunciations` takes a single file and is not written to be called
twice. The merge sits after the dependency layers so a dictionary edit does
not reinstall the conda environment; do not move that `COPY` up into the model
layer. The `COPY` takes the whole directory so `LICENSE.cmudict` reaches the
image with the entries.

**`tests/test_dictionary.py` is the only thing between a mistyped entry and a
crash.** kalpy accepts any token as a phone. Measured: an entry with a phone
the acoustic model lacks (`ER3`, a vowel with no stress digit, lowercase)
loads cleanly, aligns every other transcript, and segfaults the worker when
its word is aligned, so warm-up never sees it. The format has no comment
syntax either: `# note` parses as the word `#` with the phone `note`. A line
with no phones raises in `load_pronunciations` and the aligner never becomes
ready. The format checks run without MFA so a typo is caught before a build.
They cover `cmudict.dict` and `custom.dict` alike, and one of them fails when
the two files share a headword. Every headword must be NFC, because
`fold_accents` NFC-normalizes the transcript and a decomposed headword could
never match. In the image the same file checks that its
hardcoded phone inventory equals the model's, that every word in either file
tokenizes, and that the loaded dictionary's lines for each file's words are
exactly that file's. That last one fails on a lost or stale merge and on a
word the base dictionary already has, which kalpy would not report: a
repeated headword becomes a second pronunciation. Several lines for one word
inside a file are deliberate variants. Relax that check if variants of base
words are ever wanted. `custom.dict` has been empty since #9 because CMUdict
has all four of the words it held, so its checks pass on nothing until an
entry is added. Phones without an entry in
`stats.json` (any `AW` or `UH`, `JH`, `Y`, `ZH`, most vowels outside primary
stress) still count toward `speech_coverage` and pitch; they get no resonance
score.

from types import SimpleNamespace

import pytest

from app.aligner import (
    AlignedWord,
    Alignment,
    PhoneSpan,
    Span,
    WordSpan,
    _transcript_words,
    fold_accents,
    phase_starts,
    pool_passes,
)
from tests.conftest import FS, vowel_alignment


def stand_in_tokenizer(*vocabulary: str):
    """Lowercases, splits on whitespace, and reports the words the vocabulary lacks."""

    def tokenize(text: str) -> SimpleNamespace:
        words = [word.strip(",.") for word in text.lower().split()]
        return SimpleNamespace(oovs=[word for word in words if word not in vocabulary])

    return tokenize


def test_speech_coverage_leaves_silence_out():
    alignment = vowel_alignment()
    assert alignment.speech_coverage(1.5) == pytest.approx(1.3 / 1.5)
    assert alignment.speech_coverage(13.0) == pytest.approx(0.1)


def test_speech_coverage_counts_an_unknown_word_for_up_to_a_second():
    alignment = Alignment(
        words=[WordSpan("hi", 0.0, 0.5), WordSpan("<unk>", 0.5, 1.1), WordSpan("<unk>", 1.1, 3.1)],
        phones=[
            PhoneSpan("HH", 0.0, 0.2, 0),
            PhoneSpan("AY1", 0.2, 0.5, 0),
            PhoneSpan("spn", 0.5, 1.1),
            PhoneSpan("spn", 1.1, 3.1),
            PhoneSpan("sil", 3.1, 4.0),
        ],
        oovs=["marisol", "zorblax"],
    )
    assert alignment.speech_coverage(4.0) == pytest.approx((0.5 + 0.6 + 1.0) / 4.0)


@pytest.mark.parametrize("typed", ["José", "Jose\u0301"], ids=["composed", "decomposed"])
def test_folds_an_unknown_accented_word_onto_the_known_spelling(typed):
    assert fold_accents(f"Hola, {typed}.", stand_in_tokenizer("hola", "jose")) == "Hola, Jose."


@pytest.mark.parametrize("typed", ["Rosé", "Rose\u0301"], ids=["composed", "decomposed"])
def test_an_accented_headword_wins_over_the_fold(typed):
    assert fold_accents(typed, stand_in_tokenizer("rose", "rosé")) == "Rosé"


@pytest.mark.parametrize(
    "typed, kept",
    [
        ("Zorblàx", "Zorblàx"),
        ("Zorbla\u0300x", "Zorblàx"),
        ("Łukasz", "Łukasz"),
        ("Łódź", "Łódź"),
    ],
    ids=["composed", "decomposed", "no mark to strip", "half strips"],
)
def test_a_word_unknown_either_way_keeps_its_spelling(typed, kept):
    assert fold_accents(typed, stand_in_tokenizer("hello", "lodz")) == kept


def test_an_ascii_transcript_never_reaches_the_tokenizer():
    transcript = "Hello there, world."
    assert fold_accents(transcript, None) is transcript


def aligned(label: str, phones: list[str], start: float) -> AlignedWord:
    spans = [Span(phone, start + 0.1 * i, start + 0.1 * (i + 1)) for i, phone in enumerate(phones)]
    return AlignedWord(WordSpan(label, start, spans[-1].end), spans)


def ctm(*words: tuple[str, list[tuple[str, float, float]]]) -> SimpleNamespace:
    return SimpleNamespace(
        word_intervals=[
            SimpleNamespace(
                label=label,
                begin=phones[0][1],
                end=phones[-1][2],
                phones=[SimpleNamespace(label=p, begin=b, end=e) for p, b, e in phones],
            )
            for label, phones in words
        ]
    )


def test_phase_starts_land_on_whole_samples_a_step_apart():
    # The offset is truncated to a sample the way librosa reads a segment.
    assert [int(s * FS) for s in phase_starts(0.788, 0.01)] == [12608, 12640, 12672, 12704, 12736]
    assert [int(s * FS) for s in phase_starts(0.0, 0.01)] == [0, 32, 64, 96, 128]


def test_pooling_averages_each_word_and_phone_over_the_passes():
    alignment = pool_passes([[aligned("hi", ["HH", "AY1"], start)] for start in (0.30, 0.32, 0.34)], [], (0.0, 1.0))

    [word] = alignment.words
    hh, ay = alignment.phones
    assert (word.label, word.start, word.end) == ("hi", pytest.approx(0.32), pytest.approx(0.52))
    assert (hh.label, hh.start, hh.end, hh.word_index) == ("HH", pytest.approx(0.32), pytest.approx(0.42), 0)
    assert hh.midpoints == pytest.approx((0.35, 0.37, 0.39))
    assert ay.midpoints == pytest.approx((0.45, 0.47, 0.49))
    assert alignment.speech_span == (0.0, 1.0)


def test_one_pass_comes_through_unchanged():
    word = aligned("hi", ["HH", "AY1"], 0.3)
    alignment = pool_passes([[word]], [], None)
    assert [(p.label, p.start, p.end, p.midpoints) for p in alignment.phones] == [
        (s.label, s.start, s.end, (s.midpoint,)) for s in word.phones
    ]


def test_a_word_takes_the_pronunciation_most_passes_gave_it():
    passes = [
        [aligned("the", ["DH", "AH0"], 0.00), aligned("cat", ["K", "AE1", "T"], 0.20)],
        [aligned("the", ["DH", "IY0"], 0.02), aligned("cat", ["K", "AE1", "T"], 0.22)],
        [aligned("the", ["DH", "AH0"], 0.04), aligned("cat", ["K", "AE1", "T"], 0.24)],
    ]
    alignment = pool_passes(passes, [], None)

    assert [p.label for p in alignment.phones] == ["DH", "AH0", "K", "AE1", "T"]
    assert alignment.phones[0].start == pytest.approx(0.02)
    assert [len(p.midpoints) for p in alignment.phones] == [2, 2, 3, 3, 3]


def test_a_tie_goes_to_the_earlier_pass():
    passes = [[aligned("the", ["DH", "IY0"], 0.0)], [aligned("the", ["DH", "AH0"], 0.0)]]
    assert [p.label for p in pool_passes(passes, [], None).phones] == ["DH", "IY0"]


def test_a_pause_in_one_pass_does_not_keep_it_out_of_the_pool():
    hi = ("hi", [("HH", 0.0, 0.1), ("AY1", 0.1, 0.2)])
    plain = ctm(hi, ("there", [("DH", 0.2, 0.3), ("EH1", 0.3, 0.4)]))
    paused = ctm(hi, ("<eps>", [("sp", 0.2, 0.25)]), ("there", [("DH", 0.25, 0.35), ("EH1", 0.35, 0.45)]))

    alignment = pool_passes([_transcript_words(plain), _transcript_words(paused)], [], None)

    assert [w.label for w in alignment.words] == ["hi", "there"]
    assert alignment.words[1].start == pytest.approx(0.225)
    assert [p.word_index for p in alignment.phones] == [0, 0, 1, 1]
    assert all(len(p.midpoints) == 2 for p in alignment.phones)


def test_an_unknown_word_pools_and_counts_toward_speech_coverage():
    passes = [
        [aligned("hi", ["HH", "AY1"], 0.00), AlignedWord(WordSpan("<unk>", 0.20, 0.80), [Span("spn", 0.20, 0.80)])],
        [aligned("hi", ["HH", "AY1"], 0.02), AlignedWord(WordSpan("<unk>", 0.22, 0.60), [Span("spn", 0.22, 0.60)])],
    ]
    alignment = pool_passes(passes, ["zorblax"], None)

    spn = alignment.phones[-1]
    assert (spn.label, spn.start, spn.end, spn.word_index) == ("spn", pytest.approx(0.21), pytest.approx(0.70), None)
    assert alignment.speech_coverage(1.0) == pytest.approx(0.2 + 0.49)

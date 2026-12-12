from types import SimpleNamespace

import pytest

from app.aligner import Alignment, PhoneSpan, WordSpan, fold_accents
from tests.conftest import vowel_alignment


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

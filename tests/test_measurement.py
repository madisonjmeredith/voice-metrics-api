import numpy as np
import pytest

from app.converter import read_samples
from app.measurement import measure_phones
from tests.conftest import VOWEL_A, VOWEL_F0, vowel_alignment, vowel_signal, write_wav


def test_midpoint_reading_of_a_synthetic_vowel(vowel_a):
    phones = measure_phones(vowel_a, vowel_alignment(labels=("AA1",)))

    assert len(phones) == 1
    phone = phones[0]
    assert phone.span.midpoint == pytest.approx(0.75)
    assert phone.F[0] == pytest.approx(VOWEL_F0, abs=3.0)
    assert phone.F[1] == pytest.approx(VOWEL_A[0], rel=0.08)
    assert phone.F[2] == pytest.approx(VOWEL_A[1], rel=0.08)
    assert phone.F[3] == pytest.approx(VOWEL_A[2], rel=0.08)


def test_silence_reads_as_unvoiced(silence):
    phones = measure_phones(silence, vowel_alignment(labels=("AA1",)))
    assert phones[0].F[0] is None


def test_non_speech_phones_are_skipped(vowel_a):
    phones = measure_phones(vowel_a, vowel_alignment(labels=("AA1",)))
    assert [p.label for p in phones] == ["AA1"]
    assert phones[0].span.word_index == 1


@pytest.fixture(scope="module")
def vowel_then_tone(audio_dir, tone):
    """A 180 Hz /a/ under vowel_alignment's phones, then a tone with more voiced frames than it."""
    return write_wav(
        audio_dir / "vowel_then_tone.wav", np.concatenate([vowel_signal(180.0, VOWEL_A, 1.5), read_samples(tone)])
    )


def test_sound_outside_the_speech_does_not_set_the_pitch_floor(vowel_then_tone):
    phones = measure_phones(vowel_then_tone, vowel_alignment())

    assert [p.F[0] for p in phones] == pytest.approx([180.0] * 4, rel=0.03)

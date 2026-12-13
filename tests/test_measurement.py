import numpy as np
import pytest

from app.aligner import Alignment, PhoneSpan, WordSpan
from app.converter import read_samples
from app.measurement import measure_phones
from tests.conftest import FS, VOWEL_A, VOWEL_F0, vowel_alignment, vowel_signal, write_wav


def phone_read_at(*midpoints: float) -> Alignment:
    return Alignment(
        words=[WordSpan("ah", 0.0, 2.0)], phones=[PhoneSpan("AA1", 0.0, 2.0, 0, midpoints)], oovs=[]
    )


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


@pytest.fixture(scope="module")
def low_then_high(audio_dir):
    signal = np.concatenate([vowel_signal(150.0, VOWEL_A, 1.0), vowel_signal(250.0, VOWEL_A, 1.0)])
    return write_wav(audio_dir / "low_then_high.wav", signal)


@pytest.fixture(scope="module")
def silence_then_vowel(audio_dir):
    return write_wav(
        audio_dir / "silence_then_vowel.wav", np.concatenate([np.zeros(FS), vowel_signal(VOWEL_F0, VOWEL_A, 1.0)])
    )


def test_a_phone_from_several_passes_averages_their_readings(low_then_high):
    [phone] = measure_phones(low_then_high, phone_read_at(0.5, 1.5))
    assert phone.F[0] == pytest.approx(200.0, rel=0.03)


def test_a_reading_stands_only_when_most_passes_have_one(silence_then_vowel):
    [mostly_silent] = measure_phones(silence_then_vowel, phone_read_at(0.3, 0.6, 1.5))
    [mostly_voiced] = measure_phones(silence_then_vowel, phone_read_at(0.6, 1.3, 1.6))

    assert mostly_silent.F[0] is None
    assert mostly_voiced.F[0] == pytest.approx(VOWEL_F0, abs=3.0)

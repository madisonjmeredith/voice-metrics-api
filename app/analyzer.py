"""
Praat-based pitch and formant measurement using parselmouth.

Adapted from formantry's analyzer. The analysis parameters are the ones the
reference project's textgrid-formants.praat used when it built stats.json,
and they are kept for parity with that data rather than tuned. The one
departure: a pitch reading far under the speech's median is taken from a second
pass whose floor rules out the octave below the speaker.
"""

import math
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import parselmouth

PITCH_FLOOR = 75.0
PITCH_CEILING = 600.0
SPEAKER_FLOOR_RATIO = 0.6

# Burg formant settings from the reference Praat script:
# To Formant (burg)... 0 5 5000 0.025 50
MAX_FORMANTS = 5
FORMANT_CEILING = 5000.0
FORMANT_WINDOW = 0.025
PRE_EMPHASIS_FROM = 50.0

# F1-F3 are what stats.json describes; F4 and F5 are computed and ignored.
READ_FORMANTS = 3


def _finite(value: float) -> Optional[float]:
    """Convert Praat's NaN-for-undefined into None."""
    return None if math.isnan(value) else value


def track_pitch(sound: parselmouth.Sound, floor: float) -> parselmouth.Pitch:
    return sound.to_pitch(time_step=None, pitch_floor=floor, pitch_ceiling=PITCH_CEILING)


def speaker_floor(frequencies: np.ndarray) -> float:
    """SPEAKER_FLOOR_RATIO of the median voiced frame, never under PITCH_FLOOR."""
    voiced = frequencies[frequencies > 0]
    return max(PITCH_FLOOR, SPEAKER_FLOOR_RATIO * float(np.median(voiced))) if voiced.size else PITCH_FLOOR


class AudioAnalyzer:
    """Pitch and formant tracks for one WAV, queried at arbitrary times."""

    def __init__(self, audio_path: Path, speech: Optional[Sequence[tuple[float, float]]] = None) -> None:
        """Take the speaker floor from the frames inside `speech`'s (start, end) spans, or from all of them."""
        sound = parselmouth.Sound(str(audio_path))
        self._pitch = track_pitch(sound, PITCH_FLOOR)
        frequencies = self._pitch.selected_array["frequency"]
        self.pitch_floor = speaker_floor(frequencies if speech is None else frequencies[self._frames_in(speech)])
        self._low = (frequencies > 0) & (frequencies < self.pitch_floor)
        self._reread = track_pitch(sound, self.pitch_floor) if self._low.any() else self._pitch
        self._formant = sound.to_formant_burg(
            time_step=None,
            max_number_of_formants=MAX_FORMANTS,
            maximum_formant=FORMANT_CEILING,
            window_length=FORMANT_WINDOW,
            pre_emphasis_from=PRE_EMPHASIS_FROM,
        )

    def _frames_in(self, spans: Sequence[tuple[float, float]]) -> np.ndarray:
        times = self._pitch.xs()
        inside = np.zeros(times.size, dtype=bool)
        for start, end in spans:
            first, last = np.searchsorted(times, (start, end))
            inside[first:last] = True
        return inside

    def _reads_low(self, time: float) -> bool:
        """Whether either first-pass frame a linear read at `time` draws on is under the floor."""
        left = math.floor(self._pitch.get_frame_number_from_time(time))
        return bool(self._low[max(left - 1, 0) : max(left + 1, 0)].any())

    def get_pitch_at(self, time: float) -> Optional[float]:
        """F0 in Hz at `time`, or None where Praat found no voicing."""
        # Only low readings come from the second pass: its shorter window moves in-range readings too.
        pitch = self._reread if self._reads_low(time) else self._pitch
        value = _finite(pitch.get_value_at_time(time))
        return None if value == 0 else value

    def get_formants_at(self, time: float) -> list[Optional[float]]:
        """[F1, F2, F3] in Hz at `time`, None where a formant is unmeasurable."""
        return [
            _finite(self._formant.get_value_at_time(i, time))
            for i in range(1, READ_FORMANTS + 1)
        ]

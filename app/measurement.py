"""
One F0/F1-F3 reading per aligned phone, taken at the phone's midpoint.

This is the measurement contract of the reference project's
textgrid-formants.praat: the population statistics it produced describe
midpoint readings, so a midpoint reading is what gets compared to them. A phone
pooled from several alignment passes is read at each pass's midpoint, and the
readings are averaged.
"""

import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from app.aligner import Alignment, PhoneSpan
from app.analyzer import AudioAnalyzer


@dataclass
class MeasuredPhone:
    span: PhoneSpan
    # [F0, F1, F2, F3], None where unmeasurable. Index-aligned with stats.json.
    F: list[Optional[float]]
    outlier: bool = False
    z: Optional[list[Optional[float]]] = None
    resonance: Optional[float] = None

    @property
    def label(self) -> str:
        return self.span.label


def _average(readings: list[list[Optional[float]]]) -> list[Optional[float]]:
    columns = ([v for v in column if v is not None] for column in zip(*readings))
    return [statistics.fmean(values) if 2 * len(values) > len(readings) else None for values in columns]


def measure_phones(wav_path: Path, alignment: Alignment) -> list[MeasuredPhone]:
    phones = alignment.speech_phones
    analyzer = AudioAnalyzer(wav_path, [(p.start, p.end) for p in phones])
    return [
        MeasuredPhone(
            span=phone,
            F=_average(
                [
                    [analyzer.get_pitch_at(t), *analyzer.get_formants_at(t)]
                    for t in phone.midpoints
                ]
            ),
        )
        for phone in phones
    ]

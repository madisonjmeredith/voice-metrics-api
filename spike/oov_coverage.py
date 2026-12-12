"""
How an unknown word moves speech_coverage, and three ways to count one.

    docker run --rm --platform linux/amd64 -e PYTHONPATH=/src \
      -v "$PWD:/src:ro" -v "$DATA:/data" voice-metrics-api \
      python /src/spike/oov_coverage.py /data/manifest.json /data/oov_coverage.json
"""

import argparse
import json
import re
import statistics
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np

from spike.recognition import FS, HELLO, take_200, write_half

UNKNOWN = "zzyzxqua"
REF_POSITIONS = 15
PAIR_SETS = ("client", "say", "fixture")
MISMATCH_POSITIONS = 3
SPN_CAP = 1.0
CANDIDATES = ("today", "spn_as_speech", "spn_capped", "spn_left_out")
CONTROL_TRANSCRIPTS = {
    "none": "Can you hear me okay?",
    "last": f"Can you hear me okay, {UNKNOWN}?",
    "first": f"Hi {UNKNOWN}, can you hear me okay?",
    "two": f"Hi {UNKNOWN} {UNKNOWN}, can you hear me okay?",
}


def figures(alignment, duration: float) -> dict:
    # Not Alignment.speech_coverage, which credits spn time; `today` is the figure without that credit.
    speech = sum(p.duration for p in alignment.speech_phones)
    spans = [p.duration for p in alignment.phones if p.label == "spn"]
    spn = sum(spans)
    return {
        "today": speech / duration,
        "spn_as_speech": (speech + spn) / duration,
        "spn_capped": (speech + sum(min(s, SPN_CAP) for s in spans)) / duration,
        "spn_left_out": speech / (duration - spn) if duration > spn else 0.0,
        "speech_s": speech,
        "spn_s": spn,
        "spn_spans_s": spans,
    }


def swap(transcript: str, position: int, count: int = 1) -> str:
    tokens = transcript.split()
    for i in range(position, position + count):
        tokens[i] = re.sub(r"[^\W_][\w'’-]*[^\W_]|[^\W_]", UNKNOWN, tokens[i], count=1)
    return " ".join(tokens)


def positions(transcript: str, limit: int | None, unknown) -> list[int]:
    tokens = transcript.split()
    usable = [i for i, t in enumerate(tokens) if re.search(r"[^\W\d_]", t) and not unknown(t)]
    if limit is None or len(usable) <= limit:
        return usable
    return [usable[round(k * (len(usable) - 1) / (limit - 1))] for k in range(limit)]


def write_wav(samples: np.ndarray, out: Path) -> Path:
    with wave.open(str(out), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(FS)
        w.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())
    return out


def controls(tmp: Path) -> dict[str, Path]:
    from app.converter import read_samples

    hello = read_samples(HELLO)
    t = np.arange(20 * FS) / FS
    tone = 0.5 * np.sin(2 * np.pi * 220 * t)
    return {
        "tone4": write_wav(tone[: 4 * FS], tmp / "tone4.wav"),
        "tone20": write_wav(tone, tmp / "tone20.wav"),
        "loop7.8": write_wav(np.resize(hello, int(7.8 * FS)), tmp / "loop.wav"),
        "hello": HELLO,
    }


def dictionary_with(entries: dict[str, str], tmp: Path) -> Path:
    from app.worker import DICTIONARY_PATH

    path = tmp / "known.dict"
    lines = "".join(f"{word}\t{phones}\n" for word, phones in sorted(entries.items()))
    path.write_text(DICTIONARY_PATH.read_text() + lines)
    return path


def run(manifest_path: Path, out_path: Path) -> None:
    from app.aligner import AlignmentError, LoadedAligner
    from app.converter import convert_to_wav, get_audio_duration
    from app.worker import ACOUSTIC_DIR, DICTIONARY_PATH

    items = json.loads(manifest_path.read_text())
    tmp = Path(tempfile.mkdtemp())
    entries = {w: p for item in items for w, p in item.get("entries", {}).items()}
    shipped = LoadedAligner(ACOUSTIC_DIR, DICTIONARY_PATH)
    known = LoadedAligner(ACOUSTIC_DIR, dictionary_with(entries, tmp)) if entries else shipped
    rows = []

    def measure(case: dict, aligner, wav: Path, transcript: str, scored: bool) -> dict:
        duration = get_audio_duration(wav)
        if scored:
            alignment, code = take_200(aligner, wav, duration, transcript)
        else:
            try:
                alignment, code = aligner.align(wav, duration, transcript), "aligned"
            except AlignmentError:
                alignment, code = None, "alignment_failed"
        row = {**case, "code": code, "duration": round(duration, 2)}
        if alignment is not None:
            row.update(figures(alignment, duration), oovs=len(alignment.oovs))
        rows.append(row)
        return row

    def is_unknown(token: str) -> bool:
        return bool(known.tokenize(token).oovs)

    for item in items:
        item["wav"] = convert_to_wav(manifest_path.parent / item["audio"], tmp / f"{item['id']}.wav", 61, 30)
    items.append({"id": "hello", "set": "fixture", "wav": HELLO, "transcript": "Hello there, world."})

    for item in items:
        print(item["id"], file=sys.stderr, flush=True)
        case = {"id": item["id"], "set": item["set"]}
        truth = measure({**case, "kind": "genuine", "swap": None}, known, item["wav"], item["transcript"], True)
        if truth["code"] != "ok":
            continue
        if item.get("entries"):
            measure({**case, "kind": "real_oov", "truth": truth["today"]},
                    shipped, item["wav"], item["transcript"], True)
        limit = REF_POSITIONS if item["set"] == "ref" else None
        spots = positions(item["transcript"], limit, is_unknown)
        swaps = [[p] for p in spots]
        if item["set"] in PAIR_SETS:
            swaps += [[p, p + 1] for p in spots if p + 1 in spots]
        for swapped in swaps:
            measure({**case, "kind": "genuine", "swap": swapped, "truth": truth["today"]},
                    known, item["wav"], swap(item["transcript"], swapped[0], len(swapped)), False)

    for kind_set in ("ref", "client"):
        members = [i for i in items if i["set"] == kind_set]
        for n, item in enumerate(members):
            other = next(o for o in members[n + 1 :] + members[:n] if o["transcript"] != item["transcript"])
            half = write_half(item["wav"], tmp / f"{item['id']}-half.wav")
            for kind, wav, transcript in (("other_words", item["wav"], other["transcript"]),
                                          ("half_read", half, item["transcript"])):
                case = {"id": item["id"], "set": kind_set, "kind": kind}
                base = measure({**case, "swap": None}, known, wav, transcript, True)
                if base["code"] != "ok":
                    continue
                for position in positions(transcript, MISMATCH_POSITIONS, is_unknown):
                    measure({**case, "swap": [position], "truth": base["today"]},
                            known, wav, swap(transcript, position), True)

    for name, wav in controls(tmp).items():
        for label, transcript in CONTROL_TRANSCRIPTS.items():
            measure({"id": name, "set": "control", "kind": "control", "transcript": label},
                    known, wav, transcript, True)

    out_path.write_text(json.dumps(rows, indent=1, default=str))
    summarize(rows)


def spread(values: list[float]) -> str:
    values = sorted(values)
    return (f"n={len(values):<4} median {statistics.median(values):+.3f}  "
            f"p10 {values[len(values) // 10]:+.3f}  p90 {values[len(values) * 9 // 10]:+.3f}  "
            f"min {values[0]:+.3f}  max {values[-1]:+.3f}")


def summarize(rows: list[dict]) -> None:
    for kind in ("genuine", "real_oov", "other_words", "half_read"):
        swapped = [r for r in rows if r["kind"] == kind and "truth" in r]
        paired = [r for r in swapped if r.get("speech_s")]
        for group in sorted({r["set"] for r in paired}) + ["all"]:
            chosen = [r for r in paired if group in ("all", r["set"])]
            if not chosen:
                continue
            print(f"\n== {kind} / {group}: shift from the same audio with every word known")
            for name in CANDIDATES:
                print(f"  {name:<14} {spread([r[name] - r['truth'] for r in chosen])}")
                print(f"  {'':<14} |shift| {spread([abs(r[name] - r['truth']) for r in chosen])}")
        failed = [r for r in swapped if "today" not in r]
        if failed:
            print(f"  {len(failed)} swapped alignments failed")

    print("\n== genuine reads with every word known (would be a 200)")
    truths = [r["today"] for r in rows if r["kind"] == "genuine" and r["swap"] is None and r["code"] == "ok"]
    print(f"  {spread(truths)}")

    print("\n== controls")
    for r in rows:
        if r["kind"] != "control":
            continue
        values = "  ".join(f"{name} {r[name]:.3f}" for name in CANDIDATES if name in r)
        print(f"  {r['id']:<8} {r['transcript']:<6} {r['code']:<20} {values}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.manifest, args.out)


if __name__ == "__main__":
    main()

"""
How much a pause before the speech moves the scores, with one alignment pass and with PHASES.

    docker run --rm --platform linux/amd64 -e PYTHONPATH=/src \
      -v "$PWD:/src:ro" -v "$DATA:/data" voice-metrics-api \
      python /src/spike/frame_phase.py run /data/manifest.json /data/frame_phase.json

    ... python /src/spike/frame_phase.py summary /data/frame_phase*.json

Alignment times are valid only from one container running alone, not from a split run.
"""

import argparse
import json
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

VERSIONS = {
    "reencode": None,
    "pause 3 s": 3.0,
    "pause 3.0137 s": 3.0137,
    "pause 3 s + 1": 3 + 1 / 48000,
    "pause 3 s + 2": 3 + 2 / 48000,
}
FIGURES = {"balanced": 0.01, "median": 0.01, "pitch": 1.0}


def version(source: Path, pause, out: Path) -> Path:
    from app.converter import convert_to_wav

    browser = out.with_suffix(".48k.wav")
    speech = "aformat=channel_layouts=mono,aresample=48000"
    if pause is None:
        graph = ["-af", speech]
    else:
        graph = ["-filter_complex", f"anullsrc=channel_layout=mono:sample_rate=48000,atrim=0:{pause}[t];"
                 f"[0:a]{speech}[s];[t][s]concat=n=2:v=0:a=1"]
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(source), *graph, str(browser)], check=True)
    wav = convert_to_wav(browser, out, 61, 30)
    browser.unlink()
    return wav


def run(manifest_path: Path, out_path: Path) -> None:
    import app.aligner
    from app.aligner import AlignmentError, LoadedAligner
    from app.analyzer_pool import _measure
    from app.converter import get_audio_duration
    from app.scoring import score
    from app.pool import WARMUP_WAV
    from app.worker import ACOUSTIC_DIR, DICTIONARY_PATH, WARMUP_TRANSCRIPT

    items = json.loads(manifest_path.read_text())
    tmp = Path(tempfile.mkdtemp())
    aligner = LoadedAligner(ACOUSTIC_DIR, DICTIONARY_PATH)
    aligner.align(WARMUP_WAV, get_audio_duration(WARMUP_WAV), WARMUP_TRANSCRIPT)
    pooled = app.aligner.PHASES
    rows = []
    for item in items:
        print(item["id"], file=sys.stderr, flush=True)
        for n, (name, pause) in enumerate(VERSIONS.items()):
            wav = version(manifest_path.parent / item["audio"], pause, tmp / f"{item['id']}-{n}.wav")
            duration = get_audio_duration(wav)
            row = {"id": item["id"], "set": item["set"], "version": name}
            for count in (1, pooled):
                app.aligner.PHASES = count
                started = time.perf_counter()
                try:
                    alignment = aligner.align(wav, duration, item["transcript"])
                except AlignmentError:
                    row[str(count)] = None
                    continue
                align_s = time.perf_counter() - started
                assert max(len(p.pass_midpoints) for p in alignment.phones) <= count
                aggregates = score(_measure(wav, alignment))
                row[str(count)] = {
                    "balanced": aggregates["resonance"]["balanced"],
                    "median": aggregates["resonance"]["median"],
                    "pitch": aggregates["pitch"]["median"],
                    "align_s": align_s,
                }
            wav.unlink()
            rows.append(row)
    out_path.write_text(json.dumps(rows, indent=1))
    summary([out_path])


def passes(method: str) -> str:
    return f"{method} pass" if method == "1" else f"{method} passes"


def spread(values: list[float], over: float) -> str:
    values = sorted(values)
    return (f"median {statistics.median(values):.4f}  p90 {values[len(values) * 9 // 10]:.4f}  "
            f"max {values[-1]:.4f}  over {over:g}: {sum(v > over for v in values)}")


def summary(paths: list[Path]) -> None:
    rows = [row for path in paths for row in json.loads(path.read_text())]
    takes: dict[str, dict] = {}
    for row in rows:
        takes.setdefault(row["id"], {})[row["version"]] = row
    methods = [key for key in rows[0] if key.isdigit()]
    pooled = methods[-1]
    complete = {i: v for i, v in takes.items() if all(r[m] for r in v.values() for m in methods)}
    print(f"{len(complete)} of {len(takes)} takes aligned in every version with every pass count")

    for figure, over in FIGURES.items():
        print(f"\n== {figure}")
        for method in methods:
            label = passes(method)
            for name in list(VERSIONS)[1:]:
                shifts = [abs(v[name][method][figure] - v["reencode"][method][figure]) for v in complete.values()]
                print(f"  {label:9} {name:15} against the re-encode: {spread(shifts, over)}")
            ranges = [max(r[method][figure] for r in v.values()) - min(r[method][figure] for r in v.values())
                      for v in complete.values()]
            print(f"  {label:9} {'all five':15} spread per take:       {spread(ranges, over)}")
        moved = [v["reencode"][pooled][figure] - v["reencode"]["1"][figure] for v in complete.values()]
        print(f"  {pooled} passes against 1 on the re-encode: {spread([abs(m) for m in moved], over)}  "
              f"mean {statistics.mean(moved):+.4f}")

    print("\n== alignment time (s), Silero included")
    for method in methods:
        times = sorted(r[method]["align_s"] for v in complete.values() for r in v.values())
        print(f"  {passes(method):9} median {statistics.median(times):.3f}  max {times[-1]:.3f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    run_parser = commands.add_parser("run")
    run_parser.add_argument("manifest", type=Path)
    run_parser.add_argument("out", type=Path)
    summary_parser = commands.add_parser("summary")
    summary_parser.add_argument("outs", type=Path, nargs="+")
    args = parser.parse_args()
    if args.command == "run":
        run(args.manifest, args.out)
    else:
        summary(args.outs)


if __name__ == "__main__":
    main()

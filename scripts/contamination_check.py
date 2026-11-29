"""Background-contamination estimate for compilation audio.

For each source file: extract a 5-minute sample, run demucs (htdemucs,
two-stems=vocals) on it, then compare vocal-stem energy against the
residual (no_vocals) stem. Reports per-file:
  - overall vocals/residual SNR (dB)
  - fraction of 1-second frames where the residual is audible (> -40 dBFS)
    while vocals are active (> -45 dBFS)

Run this BEFORE the main pipeline to decide whether a full demucs pass is
needed.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).parent.parent
OUT = ROOT / "out" / "contamination"
SAMPLE_SECONDS = 300

SOURCES = [
    {"name": "data1", "audio": ROOT / "data 1.mp3"},
    {"name": "data2", "audio": ROOT / "data 2.mp3"},
]


def duration_of(path: Path) -> float:
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True)
    return float(r.stdout.strip())


def rms_db_frames(x: np.ndarray, sr: int, frame_s: float = 1.0) -> np.ndarray:
    n = int(sr * frame_s)
    usable = len(x) - len(x) % n
    frames = x[:usable].reshape(-1, n)
    rms = np.sqrt((frames ** 2).mean(axis=1) + 1e-12)
    return 20 * np.log10(rms + 1e-12)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    results = {}
    for src in SOURCES:
        name, audio = src["name"], src["audio"]
        dur = duration_of(audio)
        start = max(0.0, dur * 0.3)  # sample from 30% in, away from intros
        sample = OUT / f"{name}_sample.wav"
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-ss", str(start), "-t",
             str(SAMPLE_SECONDS), "-i", str(audio), "-ar", "44100", "-ac", "2",
             str(sample)], check=True)

        print(f"[{name}] separating 5-min sample with demucs (htdemucs)...",
              flush=True)
        subprocess.run(
            [sys.executable, "-m", "demucs", "--two-stems=vocals",
             "-n", "htdemucs", "-o", str(OUT / name), str(sample)],
            check=True)

        stem_dir = OUT / name / "htdemucs" / sample.stem
        voc, sr = sf.read(stem_dir / "vocals.wav", dtype="float32")
        res, _ = sf.read(stem_dir / "no_vocals.wav", dtype="float32")
        voc = voc.mean(axis=1) if voc.ndim > 1 else voc
        res = res.mean(axis=1) if res.ndim > 1 else res

        p_voc = float((voc ** 2).mean())
        p_res = float((res ** 2).mean())
        snr_db = 10 * np.log10(p_voc / (p_res + 1e-12))

        voc_db = rms_db_frames(voc, sr)
        res_db = rms_db_frames(res, sr)
        active = voc_db > -45
        contaminated = active & (res_db > -40)
        frac = float(contaminated.sum() / max(1, active.sum()))

        results[name] = {
            "sample_start_s": round(start, 1),
            "vocals_vs_residual_snr_db": round(float(snr_db), 2),
            "residual_audible_while_speech_pct": round(100 * frac, 1),
            "speech_active_frames": int(active.sum()),
        }
        print(f"[{name}] SNR(vocals/residual) = {snr_db:.1f} dB | "
              f"residual audible under speech: {100*frac:.1f}% of frames")

    (OUT / "report.json").write_text(json.dumps(results, indent=2))
    print("\nSaved ->", OUT / "report.json")


if __name__ == "__main__":
    main()

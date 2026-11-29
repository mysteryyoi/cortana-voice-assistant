"""Single-speaker TTS dataset pipeline (word-alignment based segmentation).

Stages (cached in out/):
  transcribe  - faster-whisper large-v3, word_timestamps=True, once per file
                -> out/whisper_<source>.json
  build       - per transcript line: windowed (+/-3s) rapidfuzz sequence
                alignment of line tokens onto whisper words; cut at aligned
                first-word start / last-word end with 50 ms padding, clamped
                so clips never overlap; lines > 15 s split at the largest
                inter-word gap. Verification (fuzz.ratio < 85 -> review CSV,
                excluded) and ECAPA speaker purity (centroid cosine < 0.75
                -> review CSV). Merges all sources into out/dataset.csv with
                a 'source' column.

Usage:
  python pipeline.py transcribe [--source data1]
  python pipeline.py build

If out/pipeline_config.json exists, its {"<source>": {"audio": "path"}}
entries override the default audio inputs (used to swap in demucs vocal
stems).
"""
import argparse
import csv
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
OUT = ROOT / "out"
CLIPS = OUT / "clips"
TMP = OUT / "tmp"

SOURCES = {
    "data1": {"audio": ROOT / "data 1.mp3", "transcript_key": "data 1"},
    "data2": {"audio": ROOT / "data 2.mp3", "transcript_key": "data 2"},
}

WINDOW_SLACK = 3.0      # +/- seconds around a line's nominal timing
PAD = 0.05              # 50 ms clip padding
MAX_CLIP_S = 15.0
VERIFY_MIN = 85         # rapidfuzz ratio threshold
# User confirmed both files are 100% the same speaker: speaker_sim is kept
# as metadata only and never gates inclusion (low values = heavy voice
# processing / emotional delivery / short clips). Pass --speaker-min to
# re-enable gating if ever needed.
SPEAKER_MIN = -1.0
MIN_CLIP_S = 1.5        # shorter clips: merge into a contiguous neighbor
MERGE_GAP = 0.2         # max source-audio gap (s) counted as contiguous

MIN_COVERAGE = 0.5      # matched fraction of line tokens for a valid alignment
SR = 44100

# ctranslate2 (faster-whisper) needs the cuDNN/cuBLAS DLLs that ship inside
# the torch wheel on Windows
_torch_lib = Path(sys.executable).parent.parent / "Lib" / "site-packages" / "torch" / "lib"
if _torch_lib.is_dir():
    os.add_dll_directory(str(_torch_lib))
    os.environ["PATH"] = str(_torch_lib) + os.pathsep + os.environ.get("PATH", "")


def load_sources():
    cfg_path = OUT / "pipeline_config.json"
    sources = {k: dict(v) for k, v in SOURCES.items()}
    if cfg_path.exists():
        for name, over in json.loads(cfg_path.read_text()).items():
            if name in sources and "audio" in over:
                sources[name]["audio"] = Path(over["audio"])
                print(f"[config] {name}: audio override -> {over['audio']}")
    return sources


def decoded_wav(audio: Path, name: str) -> Path:
    """Decode source to mono 44.1k wav once; reused by cutting/embedding."""
    TMP.mkdir(parents=True, exist_ok=True)
    wav = TMP / f"{name}_mono.wav"
    if not wav.exists() or wav.stat().st_mtime < audio.stat().st_mtime:
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(audio),
                        "-ac", "1", "-ar", str(SR), str(wav)], check=True)
    return wav


# ---------------------------------------------------------------- transcribe

def cmd_transcribe(only_source=None):
    from faster_whisper import WhisperModel
    sources = load_sources()
    model = None
    for name, src in sources.items():
        if only_source and name != only_source:
            continue
        cache = OUT / f"whisper_{name}.json"
        if cache.exists():
            print(f"[{name}] cached -> {cache}")
            continue
        if model is None:
            try:
                model = WhisperModel("large-v3", device="cuda",
                                     compute_type="float16")
            except Exception as e:
                print(f"float16 failed ({e}); retrying int8_float16")
                model = WhisperModel("large-v3", device="cuda",
                                     compute_type="int8_float16")
        wav = decoded_wav(src["audio"], name)
        print(f"[{name}] transcribing {wav.name} ...", flush=True)
        segments, info = model.transcribe(
            str(wav), language="en", word_timestamps=True, beam_size=5,
            condition_on_previous_text=False, vad_filter=False)
        words = []
        n_seg = 0
        for seg in segments:
            n_seg += 1
            for w in seg.words or []:
                words.append({"w": w.word.strip(), "s": round(w.start, 3),
                              "e": round(w.end, 3)})
            if n_seg % 50 == 0:
                print(f"  ... segment {n_seg} @ {seg.end:.0f}s", flush=True)
        cache.write_text(json.dumps(
            {"duration": info.duration, "words": words},
            ensure_ascii=False), encoding="utf-8")
        print(f"[{name}] {len(words)} words, {n_seg} segments -> {cache}")


# ------------------------------------------------------------------- helpers

BRACKETS_RE = re.compile(r"\[[^\]]*\]")
NORM_RE = re.compile(r"[^a-z0-9']+")


def norm_token(t: str) -> str:
    return NORM_RE.sub("", t.lower())


def tokenize_line(text: str):
    """-> (orig_tokens, norm_tokens, norm_to_orig_idx)"""
    orig = BRACKETS_RE.sub(" ", text).split()
    norm, idx = [], []
    for i, t in enumerate(orig):
        n = norm_token(t)
        if n:
            norm.append(n)
            idx.append(i)
    return orig, norm, idx


def local_align(line_toks, win_toks, ratio_fn):
    """Align line tokens (all of them) to a sub-span of window tokens.
    Free leading/trailing gaps in the window; gaps in the line penalized.
    Returns list of (line_i, win_j, sim) matched pairs."""
    n, m = len(line_toks), len(win_toks)
    if n == 0 or m == 0:
        return []
    GAP_LINE, GAP_WIN, BIAS = 0.45, 0.15, 0.55
    sim = [[ratio_fn(a, b) / 100.0 for b in win_toks] for a in line_toks]
    H = [[0.0] * (m + 1) for _ in range(n + 1)]
    PTR = [[0] * (m + 1) for _ in range(n + 1)]  # 1=diag 2=up(line gap) 3=left(win gap)
    for i in range(1, n + 1):
        H[i][0] = H[i - 1][0] - GAP_LINE
        PTR[i][0] = 2
    for i in range(1, n + 1):
        Hi, Hp, Pi, si = H[i], H[i - 1], PTR[i], sim[i - 1]
        for j in range(1, m + 1):
            d = Hp[j - 1] + (si[j - 1] - BIAS)
            u = Hp[j] - GAP_LINE
            l = Hi[j - 1] - (0.0 if i == n else GAP_WIN)  # free trailing win gap
            best, ptr = d, 1
            if u > best:
                best, ptr = u, 2
            if l > best:
                best, ptr = l, 3
            Hi[j], Pi[j] = best, ptr
    j = max(range(m + 1), key=lambda jj: H[n][jj])
    i, pairs = n, []
    while i > 0 and (j > 0 or PTR[i][j] == 2):
        p = PTR[i][j]
        if p == 1:
            if sim[i - 1][j - 1] >= 0.6:
                pairs.append((i - 1, j - 1, sim[i - 1][j - 1]))
            i, j = i - 1, j - 1
        elif p == 2:
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    return pairs


def window_indices(words, t0, t1):
    lo = 0
    while lo < len(words) and words[lo]["e"] < t0:
        lo += 1
    hi = lo
    while hi < len(words) and words[hi]["s"] < t1:
        hi += 1
    return lo, hi


def split_long(rec, words, norm_idx_of_orig):
    """Recursively split a clip record > MAX_CLIP_S at the largest inter-word
    gap between its aligned whisper words. rec: dict with g0,g1 (global word
    idx range), o0,o1 (orig token idx range), pairs (orig_tok_idx, word_idx)."""
    dur = words[rec["g1"]]["e"] - words[rec["g0"]]["s"]
    if dur <= MAX_CLIP_S or rec["g1"] - rec["g0"] < 1:
        return [rec]
    # largest gap between consecutive words in span
    k = max(range(rec["g0"], rec["g1"]),
            key=lambda kk: words[kk + 1]["s"] - words[kk]["e"])
    # partition orig tokens: first token matched to a word after the gap
    split_o = None
    for o, w in rec["pairs"]:
        if w > k:
            split_o = o
            break
    if split_o is None or split_o <= rec["o0"]:
        return [rec]  # cannot split text sensibly
    left = {"g0": rec["g0"], "g1": k, "o0": rec["o0"], "o1": split_o - 1,
            "pairs": [(o, w) for o, w in rec["pairs"] if w <= k]}
    right = {"g0": k + 1, "g1": rec["g1"], "o0": split_o, "o1": rec["o1"],
             "pairs": [(o, w) for o, w in rec["pairs"] if w > k]}
    if not left["pairs"] or not right["pairs"]:
        return [rec]
    return (split_long(left, words, norm_idx_of_orig) +
            split_long(right, words, norm_idx_of_orig))


def merge_short(ok):
    """Clips shorter than MIN_CLIP_S: merge into an adjacent clip when
    contiguous in the source audio (gap < MERGE_GAP and merged span within
    MAX_CLIP_S), otherwise drop. `ok` is modified in place (sorted by start).
    Returns (merge_count, dropped_clips)."""
    merges, dropped = 0, []
    while True:
        shorts = [i for i, c in enumerate(ok)
                  if c["end"] - c["start"] < MIN_CLIP_S]
        if not shorts:
            return merges, dropped
        i = min(shorts, key=lambda k: ok[k]["end"] - ok[k]["start"])
        c = ok[i]
        cands = []
        if i > 0:
            gap = c["start"] - ok[i - 1]["end"]
            if gap < MERGE_GAP and c["end"] - ok[i - 1]["start"] <= MAX_CLIP_S:
                cands.append((gap, i - 1))
        if i + 1 < len(ok):
            gap = ok[i + 1]["start"] - c["end"]
            if gap < MERGE_GAP and ok[i + 1]["end"] - c["start"] <= MAX_CLIP_S:
                cands.append((gap, i + 1))
        if not cands:
            dropped.append(ok.pop(i))
            continue
        _, j = min(cands)
        a, b = (ok[j], c) if j < i else (c, ok[j])
        keep = ok[min(i, j)]  # earlier clip's identity/stem survives
        merged = {
            **keep,
            "start": a["start"], "end": b["end"],
            "text": a["text"] + " " + b["text"],
            "whisper_text": a["whisper_text"] + " " + b["whisper_text"],
            "coverage": min(a["coverage"], b["coverage"]),
            "n_merged": a["n_merged"] + b["n_merged"],
        }
        lo = min(i, j)
        ok[lo:lo + 2] = [merged]
        merges += 1


# --------------------------------------------------------------------- build

def cmd_build(speaker_min=SPEAKER_MIN):
    import numpy as np
    import soundfile as sf
    from rapidfuzz import fuzz

    sources = load_sources()
    transcripts = json.loads(
        (OUT / "parsed_transcripts.json").read_text(encoding="utf-8"))
    CLIPS.mkdir(parents=True, exist_ok=True)

    all_rows = []
    for name, src in sources.items():
        wcache = OUT / f"whisper_{name}.json"
        wdata = json.loads(wcache.read_text(encoding="utf-8"))
        words = [w for w in wdata["words"] if norm_token(w["w"])]
        wnorm = [norm_token(w["w"]) for w in words]
        duration = wdata["duration"]
        entries = transcripts[src["transcript_key"]]
        print(f"[{name}] aligning {len(entries)} lines to {len(words)} words")

        clip_specs = []  # (line, sub-records)
        for li, e in enumerate(entries):
            t0 = e["start"] - WINDOW_SLACK
            t1 = (e["nominal_end"] if e["nominal_end"] is not None
                  else duration) + WINDOW_SLACK
            lo, hi = window_indices(words, t0, t1)
            orig, norm, n2o = tokenize_line(e["text"])
            pairs = local_align(norm, wnorm[lo:hi], fuzz.ratio)
            coverage = len(pairs) / max(1, len(norm))
            if len(pairs) < min(2, len(norm)) or coverage < MIN_COVERAGE:
                clip_specs.append({
                    "line": e, "failed": True, "coverage": coverage,
                    "orig": orig})
                continue
            gpairs = [(n2o[i], lo + j) for i, j, _ in pairs]
            rec = {"g0": gpairs[0][1], "g1": gpairs[-1][1],
                   "o0": 0, "o1": len(orig) - 1, "pairs": gpairs}
            subs = split_long(rec, words, n2o)
            clip_specs.append({
                "line": e, "failed": False, "coverage": coverage,
                "orig": orig, "subs": subs})

        # flatten to clip list with times, then clamp overlaps
        clips = []
        for spec in clip_specs:
            if spec["failed"]:
                clips.append({"spec": spec, "failed": True,
                              "line_no": spec["line"]["line_no"],
                              "text": " ".join(spec["orig"]),
                              "nominal_start": spec["line"]["start"]})
                continue
            for si, sub in enumerate(spec["subs"]):
                ln = spec["line"]["line_no"]
                clips.append({
                    "spec": spec, "failed": False, "sub": sub,
                    "line_no": ln,
                    "stem": f"{name}_{ln:04d}" + (
                        f"_{si}" if len(spec["subs"]) > 1 else ""),
                    "start": words[sub["g0"]]["s"],
                    "end": words[sub["g1"]]["e"],
                    "text": " ".join(spec["orig"][sub["o0"]:sub["o1"] + 1]),
                    "whisper_text": " ".join(
                        words[k]["w"] for k in range(sub["g0"], sub["g1"] + 1)),
                    "coverage": spec["coverage"],
                    "n_merged": 1,
                })
        ok = [c for c in clips if not c["failed"]]
        ok.sort(key=lambda c: c["start"])
        n_merged, dropped_short = merge_short(ok)
        print(f"[{name}] short-clip pass: {n_merged} merges, "
              f"{len(dropped_short)} dropped")
        for c in ok:
            c["cut_start"] = max(0.0, c["start"] - PAD)
            c["cut_end"] = min(duration, c["end"] + PAD)
        for a, b in zip(ok, ok[1:]):
            if a["cut_end"] > b["cut_start"]:
                mid = (a["end"] + b["start"]) / 2
                a["cut_end"] = min(a["cut_end"], mid)
                b["cut_start"] = max(b["cut_start"], mid)

        # write clips
        wav_path = decoded_wav(src["audio"], name)
        audio, sr = sf.read(wav_path, dtype="float32")
        cdir = CLIPS / name
        cdir.mkdir(parents=True, exist_ok=True)
        for old in cdir.glob("*.wav"):
            old.unlink()
        for c in ok:
            path = cdir / f"{c['stem']}.wav"
            s, t = int(c["cut_start"] * sr), int(c["cut_end"] * sr)
            sf.write(path, audio[s:t], sr)
            c["clip_path"] = str(path.relative_to(ROOT))
            c["verify_ratio"] = fuzz.ratio(
                " ".join(norm_token(t_) for t_ in c["text"].split()),
                " ".join(norm_token(t_) for t_ in c["whisper_text"].split()))

        failed_clips = [c for c in clips if c["failed"]]
        for c in dropped_short:
            c["short_dropped"] = True
        for c in ok + failed_clips + dropped_short:
            row = {
                "source": name,
                "clip_path": c.get("clip_path", ""),
                "text": c["text"],
                "whisper_text": c.get("whisper_text", ""),
                "start": round(c.get("cut_start", c.get("nominal_start",
                                     c.get("start", 0))), 3),
                "end": round(c.get("cut_end", c.get("end", 0)), 3),
                "duration": round(c["cut_end"] - c["cut_start"], 3)
                            if "cut_end" in c else 0,
                "verify_ratio": round(c.get("verify_ratio", 0), 1),
                "coverage": round(c.get("coverage", 0), 2),
                "n_merged": c.get("n_merged", 1),
                "align_failed": c.get("failed", False),
                "short_dropped": c.get("short_dropped", False),
            }
            all_rows.append(row)
        print(f"[{name}] {len(ok)} clips written, "
              f"{len(failed_clips)} alignment failures")

    # ------------------------------------------------ speaker purity (ECAPA)
    print("computing ECAPA speaker embeddings ...")
    import torch
    import torchaudio
    try:
        from speechbrain.inference.speaker import EncoderClassifier
    except ImportError:  # speechbrain < 1.0 (downgraded by brouhaha install)
        from speechbrain.pretrained import EncoderClassifier
    device = "cuda" if torch.cuda.is_available() else "cpu"
    clf = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir=str(OUT / "ecapa_model"), run_opts={"device": device})
    embs = {}
    with torch.no_grad():
        for row in all_rows:
            if not row["clip_path"]:
                continue
            wav, sr = torchaudio.load(str(ROOT / row["clip_path"]))
            wav = torchaudio.functional.resample(wav, sr, 16000).to(device)
            emb = clf.encode_batch(wav).squeeze()
            embs[row["clip_path"]] = torch.nn.functional.normalize(
                emb, dim=0).cpu()
    # per-source centroids: the two files have different channel/processing
    # characteristics, so a global centroid systematically penalizes the
    # smaller source; purity is judged against the same file's speaker.
    for name in sources:
        good = [embs[r["clip_path"]] for r in all_rows
                if r["source"] == name and r["clip_path"]
                and r["verify_ratio"] >= VERIFY_MIN]
        centroid = torch.nn.functional.normalize(
            torch.stack(good).mean(dim=0), dim=0)
        for row in all_rows:
            if row["source"] == name and row["clip_path"]:
                row["speaker_sim"] = round(float(
                    (embs[row["clip_path"]] @ centroid).item()), 3)
    for row in all_rows:
        row.setdefault("speaker_sim", 0.0)

    # ----------------------------------------------------------- CSV outputs
    for row in all_rows:
        reasons = []
        if row["align_failed"]:
            reasons.append("align_failed")
        elif row["short_dropped"]:
            reasons.append("short_dropped")
        else:
            if row["verify_ratio"] < VERIFY_MIN:
                reasons.append("low_verify")
            if row["speaker_sim"] < speaker_min:
                reasons.append("low_speaker_sim")
        row["flags"] = ";".join(reasons)
        row["excluded"] = bool(reasons)

    cols = ["clip_path", "text", "source", "start", "end", "duration",
            "verify_ratio", "speaker_sim", "coverage", "n_merged",
            "whisper_text", "flags", "excluded"]

    def write_csv(path, rows):
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)

    included = [r for r in all_rows if not r["excluded"]]
    flagged = [r for r in all_rows if r["excluded"]]
    write_csv(OUT / "dataset.csv", included)
    write_csv(OUT / "dataset_all.csv", all_rows)
    write_csv(OUT / "review.csv", flagged)

    total_dur = sum(r["duration"] for r in included)
    print(f"\ndataset.csv: {len(included)} clips, {total_dur/60:.1f} min")
    for name in sources:
        n = sum(1 for r in included if r["source"] == name)
        d = sum(r["duration"] for r in included if r["source"] == name)
        print(f"  {name}: {n} clips, {d/60:.1f} min")
    print(f"review.csv: {len(flagged)} flagged "
          f"({sum(1 for r in flagged if 'low_verify' in r['flags'])} low_verify, "
          f"{sum(1 for r in flagged if 'low_speaker_sim' in r['flags'])} low_speaker_sim, "
          f"{sum(1 for r in flagged if r['align_failed'])} align_failed)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["transcribe", "build"])
    ap.add_argument("--source", default=None)
    ap.add_argument("--speaker-min", type=float, default=SPEAKER_MIN)
    args = ap.parse_args()
    if args.stage == "transcribe":
        cmd_transcribe(args.source)
    else:
        cmd_build(args.speaker_min)

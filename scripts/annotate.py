"""DataSpeech annotation stage (loop-based; avoids datasets.map Arrow OOM).

Per clip:
  - SNR + C50 reverberation + speech duration  (brouhaha, GPU)
  - utterance pitch mean/std                   (penn FCNF0++, GPU)
  - speaking rate = phonemes / speech duration (g2p, CPU)
Metrics cached to out/enrichment.csv, then mapped to text labels with the
DataSpeech v01_bin_edges.json / v01_text_bins.json and composed into a
description per clip.

Usage:
  python annotate.py                     # enrich (or reuse cache) + annotate
  python annotate.py --push USER/repo    # also push private dataset to HF Hub
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
OUT = ROOT / "out"

import numpy as np
import pandas as pd

BIN_DIR = ROOT / "dataspeech" / "examples" / "tags_to_annotations"
EDGES = json.loads((BIN_DIR / "v01_bin_edges.json").read_text())
TEXT_BINS = json.loads((BIN_DIR / "v01_text_bins.json").read_text())

SPEAKER = "Cortana"
GENDER = "female"

TEMPLATES = [
    "{speaker} speaks {rate} with {monotony} delivery in a {pitch} voice; "
    "the recording is {noise} with {reverb} acoustics.",
    "In a {noise}, {reverb} recording, {speaker} delivers the line {rate}, "
    "her {pitch} voice sounding {monotony}.",
    "A {gender} speaker with a {pitch} voice talks {rate} and sounds "
    "{monotony}; the audio is {noise} and {reverb}.",
    "{speaker}'s {pitch}, {monotony} voice comes through {rate} in this "
    "{noise} recording with {reverb} sound.",
    "Delivered {rate} in a {pitch} {gender} voice with {monotony} "
    "intonation; audio quality is {noise} with {reverb} character.",
    "With {monotony} intonation and a {pitch} tone, {speaker} speaks "
    "{rate}; the track is {noise} and {reverb}.",
]


def enrich(df: pd.DataFrame) -> pd.DataFrame:
    import soundfile as sf
    import torch
    from huggingface_hub import hf_hub_download
    from pyannote.audio import Model
    from brouhaha.pipeline import RegressiveActivityDetectionPipeline
    import penn

    device = "cuda" if torch.cuda.is_available() else "cpu"
    paths = [ROOT / p for p in df["clip_path"]]

    # ---- brouhaha: SNR, C50, VAD speech duration
    print("1/3 SNR + C50 (brouhaha) ...", flush=True)
    model = Model.from_pretrained(
        Path(hf_hub_download(repo_id="ylacombe/brouhaha-best",
                             filename="best.ckpt")), strict=False)
    model.to(torch.device(device))
    pipeline = RegressiveActivityDetectionPipeline(
        segmentation=model, batch_size=32)
    pipeline.to(torch.device(device))
    ratio = 16000 / 270
    snrs, c50s, speech_durs = [], [], []
    for i, p in enumerate(paths):
        wav, sr = sf.read(p, dtype="float32")
        res = pipeline({"sample_rate": sr,
                        "waveform": torch.tensor(wav[None, :]).to(device)})
        mask = np.full(res["snr"].shape, False)
        for seg, _ in res["annotation"].itertracks():
            mask[int(seg.start * ratio):int(seg.end * ratio)] = True
        mask = ~((res["snr"] == 0.0) & (res["c50"] == 0.0)) & mask
        vad = sum(s.duration for s, _ in res["annotation"].itertracks())
        snrs.append(float(res["snr"][mask].mean()) if mask.any() else np.nan)
        c50s.append(float(res["c50"][mask].mean()) if mask.any() else np.nan)
        speech_durs.append(float(vad))
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(paths)}", flush=True)
    df["snr"], df["c50"], df["speech_duration"] = snrs, c50s, speech_durs

    # ---- penn: utterance pitch mean/std
    print("2/3 pitch (penn) ...", flush=True)
    p_means, p_stds = [], []
    for i, p in enumerate(paths):
        wav, sr = sf.read(p, dtype="float32")
        pitch, periodicity = penn.from_audio(
            torch.tensor(wav[None, :]), sr, hopsize=.01, fmin=30., fmax=1000.,
            checkpoint=None, batch_size=4096, center="half-hop",
            interp_unvoiced_at=.065,
            gpu=0 if device == "cuda" else None)
        p_means.append(float(pitch.mean()))
        p_stds.append(float(pitch.std()))
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(paths)}", flush=True)
    df["utterance_pitch_mean"], df["utterance_pitch_std"] = p_means, p_stds

    # ---- g2p: speaking rate over VAD speech duration (as dataspeech does)
    print("3/3 speaking rate (g2p) ...", flush=True)
    from g2p import make_g2p
    transducer = make_g2p("eng", "eng-ipa")
    rates, phonemes_list = [], []
    for text, dur in zip(df["text"], df["speech_duration"]):
        phonemes = transducer(str(text)).output_string
        dur = dur if dur and dur > 0 else 0.01
        rates.append(len(phonemes) / dur)
        phonemes_list.append(phonemes)
    df["speaking_rate"], df["phonemes"] = rates, phonemes_list
    return df


def to_bin(value, edges, labels):
    """8 edges -> 7 bins; out-of-range values clamp to the end bins."""
    idx = int(np.clip(np.digitize(value, edges) - 1, 0, len(labels) - 1))
    return labels[idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--push", default=None, help="HF repo id (pushed private)")
    args = ap.parse_args()

    cache = OUT / "enrichment.csv"
    if cache.exists():
        print(f"reusing cached metrics {cache}")
        df = pd.read_csv(cache)
    else:
        df = pd.read_csv(OUT / "dataset.csv")
        print(f"annotating {len(df)} clips")
        df = enrich(df)
        df.to_csv(cache, index=False, encoding="utf-8-sig")

    rows = []
    for i, row in df.iterrows():
        labels = {
            "rate": to_bin(row["speaking_rate"], EDGES["speaking_rate"],
                           TEXT_BINS["speaker_rate_bins"]),
            "noise": to_bin(row["snr"], EDGES["noise"], TEXT_BINS["snr_bins"]),
            "reverb": to_bin(row["c50"], EDGES["reverberation"],
                             TEXT_BINS["reverberation_bins"]),
            "monotony": to_bin(row["utterance_pitch_std"],
                               EDGES["speech_monotony"],
                               TEXT_BINS["utterance_level_std"]),
            "pitch": to_bin(row["utterance_pitch_mean"],
                            EDGES[f"pitch_bins_{GENDER}"],
                            TEXT_BINS["speaker_level_pitch_bins"]),
        }
        rate = ("at a moderate speed" if labels["rate"] == "moderate speed"
                else labels["rate"])
        desc = TEMPLATES[i % len(TEMPLATES)].format(
            speaker=SPEAKER, gender=GENDER, rate=rate, noise=labels["noise"],
            reverb=labels["reverb"], monotony=labels["monotony"],
            pitch=labels["pitch"])
        # grammar fixes where the "moderate intonation" label collides with
        # template wording
        desc = desc.replace("intonation intonation", "intonation")
        desc = desc.replace("sounding moderate intonation",
                            "with moderate intonation")
        desc = desc.replace("moderate intonation delivery",
                            "a moderate, even delivery")
        rows.append({
            "speaking_rate_text": labels["rate"],
            "noise_text": labels["noise"],
            "reverberation_text": labels["reverb"],
            "monotony_text": labels["monotony"],
            "pitch_text": labels["pitch"],
            "text_description": desc,
        })
    df = pd.concat([df, pd.DataFrame(rows)], axis=1)
    df["speaker_id"] = SPEAKER.lower()
    df.to_csv(OUT / "dataset_annotated.csv", index=False, encoding="utf-8-sig")
    print(f"saved {OUT / 'dataset_annotated.csv'} ({len(df)} rows)")

    print("\n--- 10 sample descriptions ---")
    for i in np.linspace(0, len(df) - 1, 10, dtype=int):
        r = df.iloc[int(i)]
        print(f"[{r['clip_path']}] {r['text_description']}")
        print(f"    text: {str(r['text'])[:80]}")

    if args.push:
        from datasets import Dataset, Audio, DatasetDict
        print(f"\npushing to {args.push} (private) ...")
        # ~40-clip eval split stratified across the speaker_sim range so eval
        # covers both clean and heavily-processed-voice clips
        rng = np.random.default_rng(42)
        bins = pd.qcut(df["speaker_sim"], q=8, labels=False, duplicates="drop")
        eval_idx = np.concatenate([
            rng.choice(df.index[bins == b], size=5, replace=False)
            for b in sorted(bins.unique())])
        is_eval = df.index.isin(eval_idx)

        def to_ds(sub):
            cols = {c: sub[c].tolist() for c in sub.columns}
            cols["audio"] = [str(ROOT / p) for p in sub["clip_path"]]
            return Dataset.from_dict(cols).cast_column("audio", Audio())

        dd = DatasetDict({"train": to_ds(df[~is_eval]),
                          "eval": to_ds(df[is_eval])})
        print({k: len(v) for k, v in dd.items()})
        dd.push_to_hub(args.push, private=True, max_shard_size="200MB")
        print("done")


if __name__ == "__main__":
    main()

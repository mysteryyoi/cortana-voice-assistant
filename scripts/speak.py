"""Run the fine-tuned Cortana voice locally.

Usage:
  python speak.py "Hello, Chief."
  python speak.py "Hello, Chief." --style calm
  python speak.py "Hello, Chief." --desc "Cortana speaks slowly with a soft, low-pitched, calm delivery."
  python speak.py "Hello, Chief." -o out.wav --no-play

Model dir defaults to B:\cortana\parler-tts-mini-v1-cortana (local download);
falls back to the private Hub repo if the folder is missing.
"""
import argparse
import os
import time
from pathlib import Path

MODEL_DIR = r"B:\cortana\parler-tts-mini-v1-cortana"
HUB_REPO = "mysteryyoi/parler-tts-mini-v1-cortana"

STYLES = {
    "tense":    "Cortana speaks quickly with a high-pitched, tense, expressive tone.",
    "calm":     "Cortana speaks slowly with a soft, low-pitched, calm delivery.",
    "neutral":  "Cortana speaks at a moderate pace in clear, close-sounding audio.",
    "default":  "Cortana speaks at a moderate pace with moderate intonation in a "
                "clear, close-sounding recording.",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("text")
    ap.add_argument("--style", choices=sorted(STYLES), default="default")
    ap.add_argument("--desc", default=None,
                    help="free-form description (overrides --style)")
    ap.add_argument("-o", "--out", default=None, help="output wav path")
    ap.add_argument("--no-play", action="store_true")
    ap.add_argument("--seed", type=int, default=None,
                    help="fix sampling seed for reproducible delivery")
    args = ap.parse_args()

    import torch
    import soundfile as sf
    from parler_tts import ParlerTTSForConditionalGeneration
    from transformers import AutoTokenizer

    source = MODEL_DIR if Path(MODEL_DIR).is_dir() else HUB_REPO
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    t0 = time.time()
    print(f"loading {source} on {device} ({dtype}) ...")
    model = ParlerTTSForConditionalGeneration.from_pretrained(
        source, torch_dtype=dtype).to(device).eval()
    tok = AutoTokenizer.from_pretrained(source)
    print(f"loaded in {time.time()-t0:.1f}s")

    desc = args.desc or STYLES[args.style]
    if args.seed is not None:
        torch.manual_seed(args.seed)
    d = tok(desc, return_tensors="pt").to(device)
    p = tok(args.text, return_tensors="pt").to(device)
    t0 = time.time()
    with torch.no_grad():
        audio = model.generate(
            input_ids=d.input_ids, attention_mask=d.attention_mask,
            prompt_input_ids=p.input_ids, prompt_attention_mask=p.attention_mask,
        ).to(torch.float32).cpu().numpy().squeeze()
    sr = model.config.sampling_rate or 44100
    print(f"generated {len(audio)/sr:.1f}s of audio in {time.time()-t0:.1f}s")

    out = Path(args.out) if args.out else (
        Path(__file__).parent.parent / "out" / "speak" /
        f"{int(time.time())}.wav")
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(out, audio, sr)
    print("saved ->", out)

    if not args.no_play:
        os.startfile(out)  # default player


if __name__ == "__main__":
    main()

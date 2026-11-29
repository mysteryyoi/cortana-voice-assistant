"""Her voice (parler-tts fine-tune) and ears (faster-whisper).

Models load lazily on first use and stay resident:
  TTS  parler mini fp16  ~2.2 GB VRAM
  STT  whisper small int8 ~0.7 GB VRAM
"""
import io
import re
import time
from pathlib import Path

import numpy as np
import soundfile as sf

MODEL_DIR = r"B:\cortana\parler-tts-mini-v1-cortana"
DATA_DIR = Path(r"B:\cortana\assistant_data")
STT_MODEL = "small"

# phrased with the exact DataSpeech bin vocabulary the model was trained on —
# in-distribution descriptions condition much more stably
STYLES = {
    "tense":   "Cortana speaks quite fast with very expressive delivery in a "
               "quite high pitch voice; the recording is very clear and very "
               "confined sounding.",
    "calm":    "Cortana speaks quite slowly with quite monotone delivery in a "
               "slightly low pitch voice; the recording is very clear and very "
               "confined sounding.",
    "neutral": "Cortana speaks at a moderate speed with moderate intonation; "
               "the recording is very clear and very confined sounding.",
    "default": "Cortana speaks at a moderate speed with moderate intonation; "
               "the recording is very clear and very confined sounding.",
}
VOICE_SEED = 452   # fixed sampling seed -> same consistent "take" every chunk

_tts = None
_stt = None


def _load_tts():
    global _tts
    if _tts is None:
        import torch
        from parler_tts import ParlerTTSForConditionalGeneration
        from transformers import AutoTokenizer
        t0 = time.time()
        model = ParlerTTSForConditionalGeneration.from_pretrained(
            MODEL_DIR, torch_dtype=torch.float16).to("cuda").eval()
        tok = AutoTokenizer.from_pretrained(MODEL_DIR)
        print(f"[voice] TTS loaded in {time.time()-t0:.1f}s")
        _tts = (model, tok)
    return _tts


def _load_stt():
    global _stt
    if _stt is None:
        from faster_whisper import WhisperModel
        t0 = time.time()
        _stt = WhisperModel(STT_MODEL, device="cuda", compute_type="int8_float16",
                            download_root=str(DATA_DIR / "whisper"))
        print(f"[voice] STT loaded in {time.time()-t0:.1f}s")
    return _stt


_MD_JUNK = re.compile(r"[*_#`~\[\]<>|]|\p{Emoji}" if False else r"[*_#`~\[\]<>|]")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def clean_for_speech(text: str) -> str:
    text = re.sub(r"```.*?```", " ", text, flags=re.S)     # code blocks
    text = _MD_JUNK.sub(" ", text)
    text = re.sub(r"https?://\S+", "a link", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _split_long(s: str, max_chars: int):
    """Break an over-long sentence on commas, then on words — never drop text."""
    if len(s) <= max_chars:
        return [s]
    parts, cur = [], ""
    for piece in re.split(r"(?<=,)\s+", s):
        while len(piece) > max_chars:          # pathological run-on: word-wrap
            cut = piece.rfind(" ", 0, max_chars)
            cut = cut if cut > 40 else max_chars
            parts.append((cur + " " + piece[:cut]).strip()); cur = ""
            piece = piece[cut:].strip()
        if len(cur) + len(piece) + 1 <= max_chars:
            cur = (cur + " " + piece).strip()
        else:
            parts.append(cur); cur = piece
    if cur:
        parts.append(cur)
    return [p for p in parts if p]


def _chunks_for_tts(text: str, max_chars: int = 190):
    """Split into sentence groups short enough for single TTS calls."""
    out, cur = [], ""
    for s in _SENT_SPLIT.split(text):
        for piece in _split_long(s, max_chars):
            if len(cur) + len(piece) + 1 <= max_chars:
                cur = (cur + " " + piece).strip()
            else:
                if cur:
                    out.append(cur)
                cur = piece
    if cur:
        out.append(cur)
    return out or [text[:max_chars]]


def synthesize(text: str, style: str = "default", seed: int | None = None) -> bytes:
    """Text -> 44.1k mono 16-bit wav bytes."""
    import torch
    model, tok = _load_tts()
    desc = STYLES.get(style, style)  # unknown style string = free-form description
    d = tok(desc, return_tensors="pt").to("cuda")
    pieces = []
    sr = model.config.sampling_rate or 44100
    gap = np.zeros(int(sr * 0.12), dtype=np.float32)
    for chunk in _chunks_for_tts(clean_for_speech(text)):
        # same seed for EVERY chunk: one consistent delivery across the whole
        # reply instead of a fresh random "take" (mood swing) per sentence
        torch.manual_seed(seed if seed is not None else VOICE_SEED)
        p = tok(chunk, return_tensors="pt").to("cuda")
        with torch.no_grad():
            audio = model.generate(
                input_ids=d.input_ids, attention_mask=d.attention_mask,
                prompt_input_ids=p.input_ids,
                prompt_attention_mask=p.attention_mask,
            ).to(torch.float32).cpu().numpy().squeeze()
        pieces.extend([audio, gap])
    wav = np.concatenate(pieces[:-1]) if pieces else np.zeros(1, dtype=np.float32)
    buf = io.BytesIO()
    sf.write(buf, wav, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def transcribe(audio_bytes: bytes) -> str:
    """Any container PyAV can decode (webm/opus from the browser, wav, ...)."""
    model = _load_stt()
    segments, _ = model.transcribe(io.BytesIO(audio_bytes), language="en",
                                   beam_size=3, vad_filter=True)
    return " ".join(s.text.strip() for s in segments).strip()

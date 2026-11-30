# Cortana — single-speaker voice cloning and a fully local voice assistant

A complete pipeline for cloning one speaker's voice from compilation audio, and a
local assistant that talks back in it. Everything runs offline on a single
consumer GPU (built and tested on an 8 GB RTX 4060 laptop, Windows 11), with
text-to-speech, speech-to-text and the LLM resident side by side.

Two halves:

1. **A dataset and fine-tuning pipeline** that turns raw compilation audio plus
   loose transcripts into a Parler-TTS training set — segmented, verified,
   speaker-filtered and style-annotated.
2. **An assistant** — FastAPI backend, local LLM via Ollama, faster-whisper ears,
   retrieval over a knowledge folder, persistent semantic memory, and a browser
   UI with a 3D avatar.

## What is not in this repository

By design, and this matters:

- **No audio.** The voice I trained on is copyrighted game dialogue. None of the
  source audio, the cut clips, or the dataset CSVs are here.
- **No model weights.** The fine-tuned checkpoint is not redistributable either.
- **No avatar model.** `app/static/models/` is gitignored — supply your own VRM.

What is here is the machinery. Point it at audio you have the right to use and
it will build you an equivalent dataset and model.

## The dataset pipeline

`scripts/pipeline.py` — word-alignment based segmentation, with every stage
cached under `out/`:

| Stage | What happens |
|---|---|
| `transcribe` | faster-whisper large-v3 with `word_timestamps=True`, once per source file |
| `build` | per transcript line, a windowed (±3 s) rapidfuzz alignment of line tokens onto whisper words; clips cut at aligned first-word start and last-word end with 50 ms padding, clamped so clips never overlap; lines over 15 s split at the largest inter-word gap |

Two automatic quality gates run during `build`, and anything that fails is
written to a review CSV and excluded rather than silently kept:

- **Transcript verification** — `fuzz.ratio < 85` between the expected line and
  what whisper actually heard.
- **Speaker purity** — ECAPA-TDNN embedding cosine against the speaker centroid,
  below 0.75.

`scripts/contamination_check.py` runs *before* the pipeline: it extracts a
5-minute sample per source, separates it with Demucs (`htdemucs`, two-stem), and
reports vocals/residual SNR plus the fraction of frames where background is
audible under active speech. That decides whether a full separation pass is
worth it — measured, not guessed.

`scripts/annotate.py` adds the DataSpeech style annotations each clip needs:
SNR and C50 reverberation (brouhaha), utterance pitch mean and standard
deviation (penn FCNF0++), and speaking rate as phonemes per second of speech
(g2p). Metrics are binned to text with the DataSpeech bin edges and composed
into one natural-language description per clip, so the model is conditioned on
descriptions drawn from the same vocabulary it was trained on.

## Fine-tuning

`kaggle_train_parler.ipynb` fine-tunes Parler-TTS mini v1 on a single T4
(fp16 + gradient checkpointing), pushing a checkpoint to a private HF repo every
epoch so a session can be stopped at any point. My run used 995 clips
(~115 minutes), split 955 train / 40 eval with the eval split stratified by
speaker similarity.

## The assistant

```
app/server.py   FastAPI app, endpoints below
app/voice.py    TTS (parler fine-tune, fp16, ~2.2 GB VRAM) + STT (whisper small int8, ~0.7 GB)
app/brain.py    Ollama-served LLM with the persona and retrieved context
app/rag.py      knowledge-folder ingestion + persistent conversation memory
app/static/     browser UI, three-vrm avatar
```

| Endpoint | Purpose |
|---|---|
| `GET /api/status` | per-component health |
| `POST /api/warmup` | load all models now (the UI calls this on page load) |
| `POST /api/ingest` | (re)index the knowledge folder |
| `POST /api/chat` | text in, reply plus sources and recalled memories out |
| `POST /api/tts` | text and style in, wav out |
| `POST /api/stt` | audio in, transcript out |
| `POST /api/voice` | audio in, transcript + reply + spoken audio out |

**Retrieval.** Any `.txt`, `.md` or `.pdf` dropped into the knowledge folder is
chunked (400 chars, 80 overlap), embedded with `all-MiniLM-L6-v2` (mean pooling,
CPU) and searched by NumPy cosine over an in-memory matrix persisted to `.npz`.
Every exchange is stored in SQLite and embedded too, so past conversations come
back semantically. At personal scale — under ~100k chunks — this beats carrying
a vector-database dependency.

**Voice styles.** `voice.py` holds a few style prompts phrased in the exact
DataSpeech bin vocabulary the model was trained on, because in-distribution
descriptions condition far more stably than free-form ones. A fixed sampling
seed keeps the same "take" across chunks of one reply.

## Running it

Prerequisites: Python 3.11, Ollama running locally, a CUDA GPU, and a fine-tuned
Parler-TTS checkpoint of your own.

```bash
git clone https://github.com/huggingface/parler-tts
git clone https://github.com/huggingface/dataspeech
python -m venv .venv && .venv/Scripts/activate
pip install -r requirements.txt
```

Set the model and data paths at the top of `app/voice.py` and `app/rag.py`, pull
a model with `ollama pull qwen2.5:7b`, then:

```bash
python -m uvicorn server:app --port 8600 --app-dir app
```

Open http://localhost:8600. First load takes about 30 seconds while the voice
and ears warm up.

## License

The code here is MIT licensed — see [LICENSE](LICENSE). Use it freely; keep the
copyright notice.

The voice, the audio and the character are not mine to license. Halo and Cortana
are trademarks of Microsoft; run this on material you have the rights to.

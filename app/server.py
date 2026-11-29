"""Cortana console — FastAPI backend.

Run:  E:\\cortana\\.venv\\Scripts\\python.exe -m uvicorn server:app --port 8600 --app-dir E:\\cortana\\app

Endpoints:
  GET  /               UI
  GET  /api/status     component health
  POST /api/warmup     load all models now (UI calls this on page load)
  POST /api/ingest     (re)index the knowledge folder
  POST /api/chat       {text} -> {reply, sources, memories}
  POST /api/tts        {text, style} -> wav bytes
  POST /api/stt        multipart audio -> {text}
  POST /api/voice      multipart audio -> {transcript, reply, sources, audio_b64}
"""
import base64
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from fastapi import FastAPI, UploadFile, File
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import brain
import rag
import voice

app = FastAPI(title="cortana-console")
knowledge = rag.Knowledge()
memory = rag.Memory()

STATIC = Path(__file__).parent / "static"


class ChatIn(BaseModel):
    text: str
    speak: bool = True
    style: str = "default"


class TtsIn(BaseModel):
    text: str
    style: str = "default"


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/status")
def status():
    return {
        "ollama": brain.is_up(),
        "model": brain.MODEL,
        "knowledge_chunks": len(knowledge.meta),
        "memories": len(memory.ids),
        "tts_loaded": voice._tts is not None,
        "stt_loaded": voice._stt is not None,
    }


@app.post("/api/warmup")
def warmup():
    voice._load_tts()
    voice._load_stt()
    rag._load_embedder()
    return {"ok": True}


@app.post("/api/ingest")
def ingest():
    return knowledge.ingest()


_MOOD_PROTOS = {
    "happy":     "That's wonderful! I'm delighted and excited, this is great.",
    "annoyed":   "Ugh, seriously? That's irritating. I'm annoyed and sarcastic.",
    "sad":       "I'm sorry, that's unfortunate. It makes me sad and somber.",
    "surprised": "What?! Really? I did not expect that at all. Astonishing.",
    "neutral":   "Here's the information you asked for, plainly stated.",
}
_mood_vecs = None


def classify_mood(text: str) -> str:
    global _mood_vecs
    import numpy as np
    if _mood_vecs is None:
        _mood_vecs = (list(_MOOD_PROTOS), rag.embed(list(_MOOD_PROTOS.values())))
    q = rag.embed([text])[0]
    names, vecs = _mood_vecs
    return names[int(np.argmax(vecs @ q))]


def _respond(user_text: str):
    k_hits = knowledge.search(user_text)
    m_hits = memory.recall(user_text)
    text = brain.reply(user_text, memory.recent(8), k_hits, m_hits)
    memory.add(user_text, text)
    return text, k_hits, m_hits, classify_mood(text)


@app.post("/api/chat")
def chat(inp: ChatIn):
    text, k_hits, m_hits, mood = _respond(inp.text)
    out = {"reply": text, "mood": mood,
           "sources": [{"source": h["source"], "sim": round(h["sim"], 2)}
                       for h in k_hits],
           "memories": len(m_hits)}
    if inp.speak:
        out["audio_b64"] = base64.b64encode(
            voice.synthesize(text, inp.style)).decode()
    return out


@app.post("/api/tts")
def tts(inp: TtsIn):
    return Response(voice.synthesize(inp.text, inp.style), media_type="audio/wav")


@app.post("/api/stt")
async def stt(audio: UploadFile = File(...)):
    return {"text": voice.transcribe(await audio.read())}


@app.post("/api/voice")
async def voice_loop(audio: UploadFile = File(...)):
    transcript = voice.transcribe(await audio.read())
    if not transcript:
        return {"transcript": "", "reply": "", "audio_b64": None}
    text, k_hits, m_hits, mood = _respond(transcript)
    return {
        "transcript": transcript,
        "reply": text,
        "mood": mood,
        "sources": [{"source": h["source"], "sim": round(h["sim"], 2)}
                    for h in k_hits],
        "memories": len(m_hits),
        "audio_b64": base64.b64encode(voice.synthesize(text)).decode(),
    }


# static tree (vendor libs, VRM model) — mounted last so /api/* wins
app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")

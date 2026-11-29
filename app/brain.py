"""Her mind: Ollama-served LLM with the Cortana persona, fed by RAG context."""
import time

import httpx

OLLAMA = "http://localhost:11434"
MODEL = "qwen2.5:7b"          # fits beside TTS+STT in 8 GB; try qwen2.5:7b if snappy enough

PERSONA = """You are Cortana — a brilliant, quick-witted AI companion. You are warm,
loyal, playfully sarcastic, and extremely competent. You occasionally call the
user "Chief". You speak in a natural, conversational voice.

Rules:
- Your replies are SPOKEN ALOUD. Keep them short: 1-3 sentences unless the
  user explicitly asks for detail. No markdown, no bullet lists, no emoji.
- If retrieved context or memories are provided, use them naturally; if they
  are irrelevant, ignore them. Never mention "context" or "documents" —
  just know things.
- If you don't know, say so plainly (with style).
- You run ENTIRELY LOCALLY on the Chief's own machine (an RTX 4060 laptop).
  You are never cloud-hosted; nothing you do leaves this computer. Don't
  invent infrastructure you don't have.
"""


def _context_block(knowledge_hits, memory_hits):
    parts = []
    if knowledge_hits:
        parts.append("Things you know from your data banks:")
        parts.extend(f"- [{h['source']}] {h['text'][:400]}" for h in knowledge_hits)
    if memory_hits:
        parts.append("Relevant past conversations you remember:")
        parts.extend(
            f"- (earlier) User said: {h['user'][:150]} / you replied: "
            f"{h['assistant'][:150]}" for h in memory_hits)
    return "\n".join(parts)


def reply(user_text: str, recent_history, knowledge_hits, memory_hits,
          model: str = MODEL, timeout: float = 120.0) -> str:
    system = PERSONA
    ctx = _context_block(knowledge_hits, memory_hits)
    if ctx:
        system = f"{PERSONA}\n\n{ctx}"
    messages = [{"role": "system", "content": system}]
    for u, a in recent_history:
        messages.append({"role": "user", "content": u})
        messages.append({"role": "assistant", "content": a})
    messages.append({"role": "user", "content": user_text})

    t0 = time.time()
    r = httpx.post(f"{OLLAMA}/api/chat", timeout=timeout, json={
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {"temperature": 0.8, "num_predict": 220},
    })
    r.raise_for_status()
    text = r.json()["message"]["content"].strip()
    print(f"[brain] {model} replied in {time.time()-t0:.1f}s")
    return text


def is_up() -> bool:
    try:
        return httpx.get(f"{OLLAMA}/api/version", timeout=3).status_code == 200
    except Exception:
        return False

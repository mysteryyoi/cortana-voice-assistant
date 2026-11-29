"""RAG: knowledge folder ingestion + persistent conversation memory.

Embeddings: sentence-transformers/all-MiniLM-L6-v2 via plain transformers
(mean pooling), CPU — the model is tiny. Vector search: numpy cosine over an
in-memory matrix, persisted to npz. At personal scale (<100k chunks) this
beats carrying a vector-DB dependency.
"""
import json
import re
import sqlite3
import time
from pathlib import Path

import numpy as np

KNOWLEDGE_DIR = Path(r"E:\cortana\knowledge")
DATA_DIR = Path(r"B:\cortana\assistant_data")
EMB_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_CHARS = 400
CHUNK_OVERLAP = 80

_emb = None


def _load_embedder():
    global _emb
    if _emb is None:
        import torch
        from transformers import AutoModel, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(EMB_MODEL)
        model = AutoModel.from_pretrained(EMB_MODEL).eval()
        _emb = (model, tok, torch)
    return _emb


def embed(texts: list[str]) -> np.ndarray:
    model, tok, torch = _load_embedder()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), 32):
            batch = tok(texts[i:i + 32], padding=True, truncation=True,
                        max_length=256, return_tensors="pt")
            h = model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).float()
            v = (h * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            v = torch.nn.functional.normalize(v, dim=1)
            out.append(v.numpy())
    return np.concatenate(out) if out else np.zeros((0, 384), dtype=np.float32)


# ------------------------------------------------------------------ knowledge

def _read_file(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader
        return "\n".join(p.extract_text() or "" for p in PdfReader(path).pages)
    return path.read_text(encoding="utf-8", errors="replace")


def _chunk(text: str):
    text = re.sub(r"\s+", " ", text).strip()
    step = CHUNK_CHARS - CHUNK_OVERLAP
    return [text[i:i + CHUNK_CHARS] for i in range(0, max(len(text), 1), step)
            if text[i:i + CHUNK_CHARS].strip()]


class Knowledge:
    def __init__(self):
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        KNOWLEDGE_DIR.mkdir(parents=True, exist_ok=True)
        self.index_path = DATA_DIR / "knowledge.npz"
        self.meta_path = DATA_DIR / "knowledge_meta.json"
        self.vecs = np.zeros((0, 384), dtype=np.float32)
        self.meta = []
        if self.index_path.exists():
            self.vecs = np.load(self.index_path)["vecs"]
            self.meta = json.loads(self.meta_path.read_text(encoding="utf-8"))

    def ingest(self) -> dict:
        """(Re)index every txt/md/pdf in the knowledge folder."""
        chunks, meta = [], []
        files = [p for p in sorted(KNOWLEDGE_DIR.rglob("*"))
                 if p.suffix.lower() in (".txt", ".md", ".pdf") and p.is_file()]
        for p in files:
            try:
                for c in _chunk(_read_file(p)):
                    # filename prefix keeps short chunks topically anchored
                    chunks.append(f"{p.stem}: {c}")
                    meta.append({"source": p.name, "text": c})
            except Exception as e:
                print(f"[rag] failed {p.name}: {e}")
        self.vecs = embed(chunks) if chunks else np.zeros((0, 384), dtype=np.float32)
        self.meta = meta
        np.savez_compressed(self.index_path, vecs=self.vecs)
        self.meta_path.write_text(json.dumps(meta, ensure_ascii=False),
                                  encoding="utf-8")
        return {"files": len(files), "chunks": len(chunks)}

    def search(self, query: str, k: int = 4, min_sim: float = 0.22):
        if not len(self.vecs):
            return []
        q = embed([query])[0]
        sims = self.vecs @ q
        idx = np.argsort(-sims)[:k]
        return [{"source": self.meta[i]["source"], "text": self.meta[i]["text"],
                 "sim": float(sims[i])} for i in idx if sims[i] >= min_sim]


# --------------------------------------------------------------------- memory

class Memory:
    """Every exchange is logged to sqlite and embedded so she can recall
    old conversations semantically."""

    def __init__(self):
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(DATA_DIR / "memory.db", check_same_thread=False)
        self.db.execute("""CREATE TABLE IF NOT EXISTS exchanges(
            id INTEGER PRIMARY KEY, ts REAL, user TEXT, assistant TEXT)""")
        self.db.commit()
        self.index_path = DATA_DIR / "memory.npz"
        self.vecs = np.zeros((0, 384), dtype=np.float32)
        self.ids = []
        if self.index_path.exists():
            d = np.load(self.index_path)
            self.vecs, self.ids = d["vecs"], list(d["ids"])

    def add(self, user: str, assistant: str):
        cur = self.db.execute(
            "INSERT INTO exchanges(ts, user, assistant) VALUES (?,?,?)",
            (time.time(), user, assistant))
        self.db.commit()
        v = embed([f"User: {user}\nCortana: {assistant}"])
        self.vecs = np.concatenate([self.vecs, v]) if len(self.vecs) else v
        self.ids.append(cur.lastrowid)
        np.savez_compressed(self.index_path, vecs=self.vecs,
                            ids=np.array(self.ids))

    def recent(self, n: int = 8):
        rows = self.db.execute(
            "SELECT user, assistant FROM exchanges ORDER BY id DESC LIMIT ?",
            (n,)).fetchall()
        return rows[::-1]

    def recall(self, query: str, k: int = 3, min_sim: float = 0.35,
               skip_recent: int = 8):
        if len(self.vecs) <= skip_recent:
            return []
        vecs, ids = self.vecs[:-skip_recent], self.ids[:-skip_recent]
        q = embed([query])[0]
        sims = vecs @ q
        idx = np.argsort(-sims)[:k]
        out = []
        for i in idx:
            if sims[i] < min_sim:
                continue
            row = self.db.execute(
                "SELECT ts, user, assistant FROM exchanges WHERE id=?",
                (int(ids[i]),)).fetchone()
            if row:
                out.append({"ts": row[0], "user": row[1], "assistant": row[2],
                            "sim": float(sims[i])})
        return out

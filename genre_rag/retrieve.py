from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .taxonomy import load_genre_config, project_root


@dataclass
class InstructionHit:
    id: str
    genre: str
    title: str
    text: str
    score: float


class InstructionRAG:
    """
    Lightweight RAG over genre-specific judging instructions.

    Uses sentence-transformers embeddings when available; falls back to
    lexical overlap ranking. Results are filtered by predicted genre, with
    global (`genre=all`) baseline chunks always eligible.
    """

    def __init__(self, instructions_path: str | Path | None = None):
        cfg = load_genre_config()
        self.cfg = cfg
        self.top_k = int(cfg["rag"].get("top_k", 3))
        path = Path(instructions_path) if instructions_path else project_root() / cfg["rag"]["instructions_path"]
        self.instructions_path = path
        self.docs: list[dict[str, Any]] = []
        self._embeddings: np.ndarray | None = None
        self._embedder = None
        self._load_docs()

    def _load_docs(self) -> None:
        docs = []
        with self.instructions_path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                docs.append(json.loads(line))
        self.docs = docs

    def _ensure_embedder(self) -> bool:
        if self._embeddings is not None:
            return True
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            return False

        model_name = self.cfg["rag"].get(
            "embedding_model", "sentence-transformers/all-MiniLM-L6-v2"
        )
        self._embedder = SentenceTransformer(model_name)
        texts = [f"{d.get('title', '')}. {d.get('text', '')}" for d in self.docs]
        self._embeddings = np.asarray(
            self._embedder.encode(texts, normalize_embeddings=True),
            dtype=np.float32,
        )
        index_dir = project_root() / self.cfg["rag"].get("index_dir", "models/judge-instruction-index")
        index_dir.mkdir(parents=True, exist_ok=True)
        np.save(index_dir / "embeddings.npy", self._embeddings)
        (index_dir / "doc_ids.json").write_text(
            json.dumps([d["id"] for d in self.docs], indent=2), encoding="utf-8"
        )
        return True

    def _lexical_scores(self, query: str) -> np.ndarray:
        q = set(w for w in query.lower().split() if len(w) > 2)
        scores = []
        for doc in self.docs:
            text = f"{doc.get('title', '')} {doc.get('text', '')}".lower()
            words = set(w for w in text.split() if len(w) > 2)
            if not q or not words:
                scores.append(0.0)
            else:
                scores.append(len(q & words) / max(1.0, len(q) ** 0.5))
        return np.asarray(scores, dtype=np.float32)

    def retrieve(
        self,
        query: str,
        genre: str | None = None,
        top_k: int | None = None,
    ) -> list[InstructionHit]:
        k = top_k or self.top_k
        if self._ensure_embedder():
            q = np.asarray(
                self._embedder.encode([query], normalize_embeddings=True),
                dtype=np.float32,
            )[0]
            scores = self._embeddings @ q
        else:
            scores = self._lexical_scores(query)

        eligible = []
        for i, doc in enumerate(self.docs):
            doc_genre = doc.get("genre", "all")
            if genre and doc_genre not in {genre, "all"}:
                continue
            eligible.append((i, float(scores[i])))

        eligible.sort(key=lambda x: x[1], reverse=True)
        hits: list[InstructionHit] = []
        for i, score in eligible[:k]:
            doc = self.docs[i]
            hits.append(
                InstructionHit(
                    id=doc["id"],
                    genre=doc.get("genre", "all"),
                    title=doc.get("title", ""),
                    text=doc.get("text", ""),
                    score=score,
                )
            )
        return hits

    def format_context(self, hits: list[InstructionHit]) -> str:
        if not hits:
            return "No genre-specific judging instructions retrieved."
        parts = []
        for h in hits:
            parts.append(
                f"[{h.genre} | {h.title} | score={h.score:.3f}]\n{h.text}"
            )
        return "\n\n".join(parts)

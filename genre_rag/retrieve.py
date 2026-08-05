from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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
    Genre-keyed judging prompts for title evaluation.

    Loads one evaluation prompt per coarse genre (plus a global baseline) and
    stacks them for every predicted genre in classifier confidence order.
    Similarity top-k is no longer used; stacking is deterministic lookup.
    """

    def __init__(self, instructions_path: str | Path | None = None):
        cfg = load_genre_config()
        self.cfg = cfg
        path = (
            Path(instructions_path)
            if instructions_path
            else project_root() / cfg["rag"]["instructions_path"]
        )
        self.instructions_path = path
        self.docs: list[dict[str, Any]] = []
        self.by_genre: dict[str, dict[str, Any]] = {}
        self._load_docs()

    def _load_docs(self) -> None:
        docs: list[dict[str, Any]] = []
        with self.instructions_path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                docs.append(json.loads(line))
        self.docs = docs
        by_genre: dict[str, dict[str, Any]] = {}
        for doc in docs:
            genre = doc.get("genre")
            if not genre:
                continue
            # One prompt per genre; later lines win if duplicates appear
            by_genre[genre] = doc
        self.by_genre = by_genre

    def stack_prompts(
        self,
        genres: list[str] | None = None,
        *,
        genre: str | None = None,
        include_baseline: bool = True,
    ) -> list[InstructionHit]:
        """
        Stack evaluation prompts: optional global baseline, then one full prompt
        per predicted genre (order preserved; duplicates skipped).
        """
        ordered: list[str] = []
        for g in genres or []:
            if g and g not in ordered and g != "all":
                ordered.append(g)
        if genre and genre != "all" and genre not in ordered:
            ordered.append(genre)

        hits: list[InstructionHit] = []
        if include_baseline and "all" in self.by_genre:
            doc = self.by_genre["all"]
            hits.append(
                InstructionHit(
                    id=doc["id"],
                    genre=doc.get("genre", "all"),
                    title=doc.get("title", ""),
                    text=doc.get("text", ""),
                    score=1.0,
                )
            )

        for i, g in enumerate(ordered):
            doc = self.by_genre.get(g)
            if doc is None:
                continue
            # Higher score for earlier (higher-confidence) genres
            score = 1.0 - (i * 0.01)
            hits.append(
                InstructionHit(
                    id=doc["id"],
                    genre=doc.get("genre", g),
                    title=doc.get("title", ""),
                    text=doc.get("text", ""),
                    score=score,
                )
            )
        return hits

    def retrieve(
        self,
        query: str,
        genre: str | None = None,
        genres: list[str] | None = None,
        top_k: int | None = None,
    ) -> list[InstructionHit]:
        """Compat wrapper: ignore query/top_k; stack prompts for predicted genres."""
        _ = query, top_k
        return self.stack_prompts(genres=genres, genre=genre)

    def format_context(self, hits: list[InstructionHit]) -> str:
        return self.format_stacked_context(hits)

    def format_stacked_context(self, hits: list[InstructionHit]) -> str:
        if not hits:
            return "No genre-specific judging instructions available."
        parts = []
        for h in hits:
            label = "global baseline" if h.genre == "all" else h.genre
            parts.append(f"[{label} | {h.title}]\n{h.text}")
        return "\n\n".join(parts)

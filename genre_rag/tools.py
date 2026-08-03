from __future__ import annotations

from functools import lru_cache
from typing import Any

from .classifier import GenreClassifier
from .retrieve import InstructionRAG


@lru_cache(maxsize=1)
def _classifier() -> GenreClassifier:
    return GenreClassifier().load()


@lru_cache(maxsize=1)
def _rag() -> InstructionRAG:
    return InstructionRAG()


def classify_chapter_genre(text: str, top_k: int = 3) -> dict[str, Any]:
    """Tool: multi-label classify chapter text into coarse story genres."""
    pred = _classifier().predict(text, top_k=top_k)
    return {
        "genres": pred.genres,
        "scores": pred.scores,
        "genre": pred.genre,  # top genre (compat)
        "confidence": pred.confidence,
        "top_k": pred.top_k,
    }


def retrieve_judge_instructions(
    chapter_text: str,
    genre: str | None = None,
    genres: list[str] | None = None,
    top_k: int = 3,
) -> dict[str, Any]:
    """
    Tool: stack one title-evaluation prompt per predicted genre (+ global baseline).

    Pass one or more genres from classify_chapter_genre. If omitted, classify first.
    ``top_k`` is accepted for API compat but unused (all predicted genres are stacked).
    ``chapter_text`` is only used when genres must be classified first.
    """
    _ = top_k
    classification = None
    resolved_genres = list(genres or [])
    if genre and genre not in resolved_genres:
        resolved_genres.append(genre)
    if not resolved_genres:
        classification = classify_chapter_genre(chapter_text, top_k=3)
        resolved_genres = list(classification["genres"])

    hits = _rag().stack_prompts(genres=resolved_genres)
    context = _rag().format_stacked_context(hits)
    return {
        "genres": resolved_genres,
        "genre": resolved_genres[0] if resolved_genres else None,
        "classification": classification,
        "instructions": [
            {
                "id": h.id,
                "genre": h.genre,
                "title": h.title,
                "text": h.text,
                "score": h.score,
            }
            for h in hits
        ],
        "context": context,
        "stacked_prompt": context,
    }


def build_genre_judge_context(chapter_text: str, top_k: int = 3) -> dict[str, Any]:
    """Classify (multi-label) + stack per-genre evaluation prompts for the judge."""
    classification = classify_chapter_genre(chapter_text, top_k=max(top_k, 3))
    retrieval = retrieve_judge_instructions(
        chapter_text,
        genres=classification["genres"],
    )
    return {
        "genres": classification["genres"],
        "genre": classification["genre"],
        "confidence": classification["confidence"],
        "scores": classification["scores"],
        "top_k": classification["top_k"],
        "instructions": retrieval["instructions"],
        "context": retrieval["context"],
        "stacked_prompt": retrieval["stacked_prompt"],
    }


def openai_tool_schemas() -> list[dict[str, Any]]:
    """OpenAI/NVIDIA-NIM tool schemas for genre classify + stacked instruction prompts."""
    return [
        {
            "type": "function",
            "function": {
                "name": "classify_chapter_genre",
                "description": (
                    "Multi-label classify chapter/story text into coarse genres "
                    "(fantasy, science_fiction, mystery_crime, romance, etc.). "
                    "Returns all genres above threshold plus ranked scores."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "text": {
                            "type": "string",
                            "description": "Chapter or story passage to classify",
                        },
                        "top_k": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 5,
                            "description": "How many top-scoring genres to include in top_k",
                        },
                    },
                    "required": ["text"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "retrieve_judge_instructions",
                "description": (
                    "Stack one title-evaluation prompt per predicted genre "
                    "(plus a global baseline). Pass genres from "
                    "classify_chapter_genre when available; multiple genres "
                    "are concatenated in confidence order."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "chapter_text": {
                            "type": "string",
                            "description": (
                                "Chapter text; used to classify genres when "
                                "genres are not provided"
                            ),
                        },
                        "genres": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "One or more coarse genre labels to stack",
                        },
                        "genre": {
                            "type": "string",
                            "description": "Optional single genre (compat); merged into genres",
                        },
                        "top_k": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 5,
                            "description": "Unused; kept for API compatibility",
                        },
                    },
                    "required": ["chapter_text"],
                    "additionalProperties": False,
                },
            },
        },
    ]


TOOL_DISPATCH = {
    "classify_chapter_genre": lambda args: classify_chapter_genre(
        text=args["text"], top_k=int(args.get("top_k", 3))
    ),
    "retrieve_judge_instructions": lambda args: retrieve_judge_instructions(
        chapter_text=args["chapter_text"],
        genre=args.get("genre"),
        genres=args.get("genres"),
        top_k=int(args.get("top_k", 3)),
    ),
}

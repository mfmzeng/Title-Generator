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
    """Tool: classify chapter text into a coarse story genre."""
    pred = _classifier().predict(text, top_k=top_k)
    return {
        "genre": pred.genre,
        "confidence": pred.confidence,
        "top_k": pred.top_k,
    }


def retrieve_judge_instructions(
    chapter_text: str,
    genre: str | None = None,
    top_k: int = 3,
) -> dict[str, Any]:
    """
    Tool: RAG-retrieve judging instructions for title quality assessment.

    If genre is omitted, classify the chapter first.
    """
    resolved_genre = genre
    classification = None
    if not resolved_genre:
        classification = classify_chapter_genre(chapter_text, top_k=3)
        resolved_genre = classification["genre"]

    hits = _rag().retrieve(chapter_text, genre=resolved_genre, top_k=top_k)
    return {
        "genre": resolved_genre,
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
        "context": _rag().format_context(hits),
    }


def build_genre_judge_context(chapter_text: str, top_k: int = 3) -> dict[str, Any]:
    """Classify + retrieve in one call for injecting into the judge prompt."""
    classification = classify_chapter_genre(chapter_text, top_k=3)
    retrieval = retrieve_judge_instructions(
        chapter_text,
        genre=classification["genre"],
        top_k=top_k,
    )
    return {
        "genre": classification["genre"],
        "confidence": classification["confidence"],
        "top_k": classification["top_k"],
        "instructions": retrieval["instructions"],
        "context": retrieval["context"],
    }


def openai_tool_schemas() -> list[dict[str, Any]]:
    """OpenAI/NVIDIA-NIM tool schemas for genre classify + instruction RAG."""
    return [
        {
            "type": "function",
            "function": {
                "name": "classify_chapter_genre",
                "description": (
                    "Classify chapter/story text into a coarse genre used for "
                    "title-judging conventions (fantasy, science_fiction, mystery_crime, etc.)."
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
                            "description": "How many genre candidates to return",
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
                    "Retrieve genre-specific chapter-title judging instructions via RAG. "
                    "Pass genre from classify_chapter_genre when available."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "chapter_text": {
                            "type": "string",
                            "description": "Chapter text used as the retrieval query",
                        },
                        "genre": {
                            "type": "string",
                            "description": "Coarse genre label; if omitted, classify first",
                        },
                        "top_k": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 5,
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
        top_k=int(args.get("top_k", 3)),
    ),
}

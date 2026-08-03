"""Train the coarse chapter genre classifier on Kaggle book+genre data.

Dataset: Mike Russell — 10,000 Books and Their Genres (standardized)
  https://www.kaggle.com/datasets/michaelrussell4/10000-books-and-their-genres-standardized

Texts: Project Gutenberg (public domain)
Genres: Goodreads community labels
Packaging: Kaggle lists CC0 — document dual provenance for your course

Usage:
  .\\.venv\\Scripts\\python.exe scripts\\train_genre_classifier.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from genre_rag.classifier import train_genre_classifier


if __name__ == "__main__":
    train_genre_classifier(max_books=None, max_chapters_per_book=6, threshold=0.35)

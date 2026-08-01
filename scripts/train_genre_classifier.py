"""Train the coarse chapter genre classifier (TF-IDF + LogisticRegression).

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
    train_genre_classifier()

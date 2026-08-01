from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from .taxonomy import load_genre_config, map_fine_to_coarse, project_root

_WORD_RE = re.compile(r"[a-z0-9']+")


def _normalize_text(text: str) -> str:
    return " ".join(_WORD_RE.findall(text.lower()))


@dataclass
class GenrePrediction:
    genre: str
    confidence: float
    top_k: list[dict[str, Any]]


class GenreClassifier:
    """
    Chapter genre classifier.

    Primary artifact is a sklearn TF-IDF + LogisticRegression pipeline
    (fast tool-friendly). Optional DistilBERT weights are supported if present
    under models/genre-classifier-transformer/.
    """

    def __init__(self, model_dir: str | Path | None = None):
        cfg = load_genre_config()
        self.cfg = cfg
        self.labels: list[str] = list(cfg["coarse_genres"])
        self.label2id = {label: i for i, label in enumerate(self.labels)}
        self.id2label = {i: label for label, i in self.label2id.items()}
        default_dir = project_root() / cfg["classifier"]["output_dir"]
        self.model_dir = Path(model_dir) if model_dir else default_dir
        self.pipeline: Pipeline | None = None

    @property
    def model_path(self) -> Path:
        return self.model_dir / "genre_classifier.joblib"

    @property
    def is_ready(self) -> bool:
        return self.model_path.exists()

    def load(self) -> "GenreClassifier":
        if not self.is_ready:
            raise FileNotFoundError(
                f"No genre classifier at {self.model_path}. "
                "Run scripts/train_genre_classifier.py first."
            )
        payload = joblib.load(self.model_path)
        self.pipeline = payload["pipeline"]
        self.labels = payload["labels"]
        self.label2id = {label: i for i, label in enumerate(self.labels)}
        self.id2label = {i: label for i, label in enumerate(self.labels)}
        return self

    def predict(self, text: str, top_k: int = 3) -> GenrePrediction:
        if self.pipeline is None:
            self.load()
        assert self.pipeline is not None
        probs = self.pipeline.predict_proba([_normalize_text(text)])[0]
        classes = list(self.pipeline.classes_)
        order = np.argsort(-probs)
        ranked = [
            {"genre": str(classes[int(i)]), "confidence": float(probs[int(i)])}
            for i in order[: max(1, top_k)]
        ]
        return GenrePrediction(
            genre=ranked[0]["genre"],
            confidence=ranked[0]["confidence"],
            top_k=ranked,
        )


def _load_rows(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    raw = load_dataset("FareedKhan/1k_stories_100_genre", split="train")
    rows = []
    for row in raw:
        coarse = map_fine_to_coarse(row["genre"], cfg)
        if coarse not in cfg["coarse_genres"]:
            continue
        rows.append(
            {
                "text": _normalize_text(row["story"]),
                "label": coarse,
                "fine_genre": row["genre"],
            }
        )
    return rows


def train_genre_classifier(
    output_dir: str | Path | None = None,
    seed: int = 42,
) -> Path:
    """Train TF-IDF + LogisticRegression coarse genre classifier."""
    cfg = load_genre_config()
    out = Path(output_dir) if output_dir else project_root() / cfg["classifier"]["output_dir"]
    out.mkdir(parents=True, exist_ok=True)

    rows = _load_rows(cfg)
    texts = [r["text"] for r in rows]
    labels = [r["label"] for r in rows]
    label_names = list(cfg["coarse_genres"])

    x_train, x_test, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=0.15,
        random_state=seed,
        stratify=labels,
    )

    pipeline = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    max_df=0.9,
                    max_features=80000,
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    solver="saga",
                    random_state=seed,
                ),
            ),
        ]
    )
    pipeline.fit(x_train, y_train)
    pred = pipeline.predict(x_test)
    metrics = {
        "accuracy": float(accuracy_score(y_test, pred)),
        "macro_f1": float(f1_score(y_test, pred, average="macro", labels=label_names, zero_division=0)),
        "report": classification_report(
            y_test, pred, labels=label_names, zero_division=0, output_dict=True
        ),
        "train_size": len(x_train),
        "test_size": len(x_test),
    }

    payload = {
        "pipeline": pipeline,
        "labels": label_names,
        "metrics": metrics,
        "base_model": "sklearn_tfidf_logreg",
    }
    joblib.dump(payload, out / "genre_classifier.joblib")
    (out / "genre_meta.json").write_text(
        json.dumps(
            {
                "labels": label_names,
                "base_model": "sklearn_tfidf_logreg",
                "metrics": {
                    "accuracy": metrics["accuracy"],
                    "macro_f1": metrics["macro_f1"],
                    "train_size": metrics["train_size"],
                    "test_size": metrics["test_size"],
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps(payload["metrics"] | {"report": "see genre_meta/report in joblib"}, indent=2))
    print(f"accuracy={metrics['accuracy']:.3f} macro_f1={metrics['macro_f1']:.3f}")
    print(f"Saved genre classifier -> {out / 'genre_classifier.joblib'}")
    return out

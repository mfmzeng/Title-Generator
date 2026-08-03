from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MultiLabelBinarizer

from .kaggle_books import load_prepared_split, prepare_kaggle_chapter_dataset
from .taxonomy import load_genre_config, project_root

_WORD_RE = re.compile(r"[a-z0-9']+")


def _normalize_text(text: str) -> str:
    return " ".join(_WORD_RE.findall(text.lower()))


@dataclass
class GenrePrediction:
    """Multi-label genre prediction."""

    genres: list[str]
    scores: dict[str, float]
    top_k: list[dict[str, Any]]

    @property
    def genre(self) -> str:
        """Highest-scoring genre (compat)."""
        return self.genres[0] if self.genres else (self.top_k[0]["genre"] if self.top_k else "literary_drama")

    @property
    def confidence(self) -> float:
        if not self.genres:
            return float(self.top_k[0]["confidence"]) if self.top_k else 0.0
        return float(self.scores.get(self.genres[0], 0.0))


class GenreClassifier:
    """Multi-label chapter genre classifier (TF-IDF + OneVsRest logistic)."""

    def __init__(self, model_dir: str | Path | None = None):
        cfg = load_genre_config()
        self.cfg = cfg
        self.labels: list[str] = list(cfg["coarse_genres"])
        self.label2id = {label: i for i, label in enumerate(self.labels)}
        self.id2label = {i: label for label, i in self.label2id.items()}
        default_dir = project_root() / cfg["classifier"]["output_dir"]
        self.model_dir = Path(model_dir) if model_dir else default_dir
        self.pipeline: Pipeline | None = None
        self.mlb: MultiLabelBinarizer | None = None
        self.threshold = float(cfg.get("classifier", {}).get("decision_threshold", 0.35))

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
        self.mlb = payload.get("mlb")
        self.labels = payload["labels"]
        self.threshold = float(payload.get("threshold", self.threshold))
        self.label2id = {label: i for i, label in enumerate(self.labels)}
        self.id2label = {i: label for i, label in enumerate(self.labels)}
        return self

    def _positive_probs(self, text: str) -> np.ndarray:
        assert self.pipeline is not None
        proba = self.pipeline.predict_proba([_normalize_text(text)])
        # OneVsRest + multilabel: list of (n_samples, 2) arrays
        if isinstance(proba, list):
            return np.asarray([p[0, 1] for p in proba], dtype=np.float64)
        arr = np.asarray(proba)
        if arr.ndim == 2 and arr.shape[0] == 1:
            return arr[0]
        return arr.reshape(-1)

    def predict(self, text: str, top_k: int = 3, threshold: float | None = None) -> GenrePrediction:
        if self.pipeline is None:
            self.load()
        assert self.pipeline is not None and self.mlb is not None

        thr = self.threshold if threshold is None else threshold
        probs = self._positive_probs(text)
        classes = list(self.mlb.classes_)
        scores = {str(c): float(probs[i]) for i, c in enumerate(classes)}
        order = np.argsort(-probs)

        ranked = [
            {"genre": str(classes[int(i)]), "confidence": float(probs[int(i)])}
            for i in order[: max(1, top_k)]
        ]
        positive = [
            str(classes[int(i)])
            for i in order
            if float(probs[int(i)]) >= thr
        ]
        specific = [g for g in positive if g != "literary_drama"]
        if specific:
            positive = specific
        # Always keep at least the top non-literary genre when possible
        if not positive:
            for item in ranked:
                if item["genre"] != "literary_drama":
                    positive = [item["genre"]]
                    break
            if not positive and ranked:
                positive = [ranked[0]["genre"]]

        return GenrePrediction(genres=positive, scores=scores, top_k=ranked)


def train_genre_classifier(
    output_dir: str | Path | None = None,
    seed: int = 42,
    max_books: int | None = None,
    max_chapters_per_book: int = 6,
    threshold: float = 0.35,
    max_iter: int = 1000,
) -> Path:
    """
    Multi-label train on Mike Russell's Kaggle book+genre dataset.

    Chapters inherit *all* mapped coarse genres from the book (noisy).
    Split is by book_id.
    """
    cfg = load_genre_config()
    out = Path(output_dir) if output_dir else project_root() / cfg["classifier"]["output_dir"]
    out.mkdir(parents=True, exist_ok=True)

    prepared = load_prepared_split()
    # Force rebuild when requesting full corpus vs a cached partial split
    if prepared is not None and max_books is None:
        meta_path = project_root() / "data" / "genre_chapters" / "meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("max_books_requested") != "all":
                prepared = None
    if prepared is not None:
        train_rows, test_rows = prepared
        prepared_dir = project_root() / "data" / "genre_chapters"
        print(
            f"Reusing multilabel prepared split at {prepared_dir} "
            f"({len(train_rows)} train / {len(test_rows)} test chapters)"
        )
    else:
        print("Building multilabel chapter split...")
        train_rows, test_rows, prepared_dir = prepare_kaggle_chapter_dataset(
            max_books=max_books,
            max_chapters_per_book=max_chapters_per_book,
            seed=seed,
        )
    if not train_rows or not test_rows:
        raise RuntimeError("No training rows produced from Kaggle books dataset")

    label_names = [g for g in cfg["coarse_genres"] if g != "speculative"]
    allowed = set(label_names)

    def _clean(labs: list[str]) -> list[str]:
        return [x for x in labs if x in allowed]

    train_rows = [r for r in train_rows if _clean(r["labels"])]
    test_rows = [r for r in test_rows if _clean(r["labels"])]

    mlb = MultiLabelBinarizer(classes=label_names)
    x_train = [_normalize_text(r["text"]) for r in train_rows]
    y_train = mlb.fit_transform([_clean(r["labels"]) for r in train_rows])
    x_test = [_normalize_text(r["text"]) for r in test_rows]
    y_test = mlb.transform([_clean(r["labels"]) for r in test_rows])

    pos_counts = {lab: int(y_train[:, i].sum()) for i, lab in enumerate(mlb.classes_)}
    print("Positive label counts (train):", pos_counts)
    print(f"Avg labels/chapter train={y_train.sum(axis=1).mean():.2f}")

    print(f"Fitting multilabel classifier on {len(x_train)} train / {len(x_test)} test chapters...")
    pipeline = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=3,
                    max_df=0.9,
                    max_features=60000,
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                OneVsRestClassifier(
                    LogisticRegression(
                        max_iter=max_iter,
                        class_weight="balanced",
                        solver="liblinear",
                        random_state=seed,
                    )
                ),
            ),
        ]
    )
    pipeline.fit(x_train, y_train)
    print("Fit complete; evaluating...")

    # Thresholded predictions for metrics
    proba_list = pipeline.predict_proba(x_test)
    if isinstance(proba_list, list):
        y_score = np.column_stack([p[:, 1] for p in proba_list])
    else:
        y_score = np.asarray(proba_list)
    y_pred = (y_score >= threshold).astype(int)
    # Ensure at least one label per row
    for i in range(y_pred.shape[0]):
        if y_pred[i].sum() == 0:
            y_pred[i, int(np.argmax(y_score[i]))] = 1

    metrics = {
        "subset_accuracy": float((y_pred == y_test).all(axis=1).mean()),
        "micro_f1": float(f1_score(y_test, y_pred, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
        "samples_f1": float(f1_score(y_test, y_pred, average="samples", zero_division=0)),
        "report": classification_report(
            y_test,
            y_pred,
            target_names=list(mlb.classes_),
            zero_division=0,
            output_dict=True,
        ),
        "threshold": threshold,
        "train_size": len(x_train),
        "test_size": len(x_test),
        "train_books": len({r["book_id"] for r in train_rows}),
        "test_books": len({r["book_id"] for r in test_rows}),
        "avg_labels_train": float(y_train.sum(axis=1).mean()),
        "avg_labels_test": float(y_test.sum(axis=1).mean()),
        "prepared_dir": str(prepared_dir),
        "source": "kaggle:michaelrussell4/10000-books-and-their-genres-standardized",
        "label_notes": (
            "Multi-label: chapters inherit all mapped book-level Goodreads genres (noisy). "
            "Texts from Project Gutenberg; genres from Goodreads; Kaggle packaging claims CC0."
        ),
        "multilabel": True,
    }

    payload = {
        "pipeline": pipeline,
        "mlb": mlb,
        "labels": list(mlb.classes_),
        "threshold": threshold,
        "metrics": metrics,
        "base_model": "sklearn_tfidf_ovr_multilabel_kaggle_books",
    }
    joblib.dump(payload, out / "genre_classifier.joblib")
    (out / "genre_meta.json").write_text(
        json.dumps(
            {
                "labels": list(mlb.classes_),
                "base_model": payload["base_model"],
                "multilabel": True,
                "threshold": threshold,
                "metrics": {
                    k: metrics[k]
                    for k in (
                        "subset_accuracy",
                        "micro_f1",
                        "macro_f1",
                        "samples_f1",
                        "threshold",
                        "train_size",
                        "test_size",
                        "train_books",
                        "test_books",
                        "avg_labels_train",
                        "avg_labels_test",
                        "source",
                        "label_notes",
                        "prepared_dir",
                        "multilabel",
                    )
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "subset_accuracy": metrics["subset_accuracy"],
                "micro_f1": metrics["micro_f1"],
                "macro_f1": metrics["macro_f1"],
                "samples_f1": metrics["samples_f1"],
                "train_size": metrics["train_size"],
                "test_size": metrics["test_size"],
            },
            indent=2,
        )
    )
    print(
        f"micro_f1={metrics['micro_f1']:.3f} macro_f1={metrics['macro_f1']:.3f} "
        f"samples_f1={metrics['samples_f1']:.3f} subset_acc={metrics['subset_accuracy']:.3f}"
    )
    print(f"Saved multilabel genre classifier -> {out / 'genre_classifier.joblib'}")
    return out

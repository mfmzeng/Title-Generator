"""
Prepare chapter-level training rows from Mike Russell's Kaggle dataset
“10,000 Books and Their Genres (standardized)”.

Pipeline:
  full book + Goodreads genres
    → fiction filter
    → strip Gutenberg boilerplate
    → chapter / chunk split (chapters inherit book genres; labels are noisy)
    → map to coarse taxonomy
    → book-level train/test split (no chapter leakage across splits)

Sources to document:
  - Project Gutenberg: public-domain book text
  - Goodreads: community genre labels (scraped)
  - Kaggle packaging: CC0 (verify acceptability for your course)
"""

from __future__ import annotations

import ast
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from .taxonomy import load_genre_config, map_fine_to_coarse, project_root

CHAPTER_SPLIT_RE = re.compile(
    r"(?m)^\s*(?:CHAPTER|Chapter|BOOK|Book|PART|Part)\s+"
    r"(?:[IVXLCDM]+\b|\d+\b|[A-Z][A-Za-z\-']*)"
    r"(?:[^\n]{0,80})?\n+"
)
GUTENBERG_START_RE = re.compile(
    r"\*\*\*\s*START OF (THIS|THE) PROJECT GUTENBERG EBOOK.*?\*\*\*",
    re.IGNORECASE | re.DOTALL,
)
GUTENBERG_END_RE = re.compile(
    r"\*\*\*\s*END OF (THIS|THE) PROJECT GUTENBERG EBOOK.*?\*\*\*",
    re.IGNORECASE | re.DOTALL,
)

# Labels that strongly suggest nonfiction / reference (drop book if any dominate)
NONFICTION_MARKERS = {
    "nonfiction",
    "non-fiction",
    "non fiction",
    "biography",
    "autobiography",
    "memoir",
    "history",
    "philosophy",
    "religion",
    "science",
    "mathematics",
    "reference",
    "essays",
    "politics",
    "economics",
    "self help",
    "self-help",
    "business",
    "cookbooks",
    "travel",
    "education",
    "psychology",
    "sociology",
    "anthropology",
    "literary criticism",
    "writing",
    "language",
    "dictionaries",
    "encyclopedias",
}

FICTION_MARKERS = {
    "fiction",
    "novels",
    "literature",
    "classics",
    "fantasy",
    "science fiction",
    "mystery",
    "thriller",
    "horror",
    "romance",
    "adventure",
    "historical fiction",
    "young adult",
    "childrens",
    "children's",
    "crime",
    "western",
    "poetry",  # keep poetry out separately below
}


def resolve_kaggle_dataset_dir(explicit: str | Path | None = None) -> Path:
    if explicit:
        path = Path(explicit)
        if path.exists():
            return path
        raise FileNotFoundError(path)

    cache_root = Path.home() / ".cache" / "kagglehub" / "datasets" / "michaelrussell4" / "10000-books-and-their-genres-standardized"
    if cache_root.exists():
        versions = sorted(cache_root.glob("*"), key=lambda p: p.stat().st_mtime, reverse=True)
        for v in versions:
            if v.is_dir() and any(v.rglob("*.csv")):
                return v

    # Download via kagglehub if missing
    import kagglehub

    downloaded = Path(
        kagglehub.dataset_download("michaelrussell4/10000-books-and-their-genres-standardized")
    )
    return downloaded


def find_books_csv(dataset_dir: Path) -> Path:
    csvs = list(dataset_dir.rglob("*.csv"))
    if not csvs:
        raise FileNotFoundError(f"No CSV found under {dataset_dir}")
    # Prefer files with "book" in the name
    ranked = sorted(
        csvs,
        key=lambda p: (
            0 if "book" in p.name.lower() else 1,
            -p.stat().st_size,
        ),
    )
    return ranked[0]


def parse_genres(value: Any) -> list[str]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []
    if isinstance(value, (list, set, tuple)):
        return [str(g).strip() for g in value if str(g).strip()]
    text = str(value).strip()
    if not text:
        return []
    # Dataset stores genres as a Python set/list literal, e.g. "{'horror', 'mystery'}"
    if (text.startswith("{") and text.endswith("}")) or (text.startswith("[") and text.endswith("]")):
        try:
            parsed = ast.literal_eval(text)
            if isinstance(parsed, (set, list, tuple)):
                return [str(g).strip() for g in parsed if str(g).strip()]
        except Exception:
            pass
        try:
            parsed = json.loads(text.replace("'", '"'))
            if isinstance(parsed, list):
                return [str(g).strip() for g in parsed if str(g).strip()]
        except Exception:
            pass
    for sep in ("|", ";", "/"):
        if sep in text:
            return [p.strip() for p in text.split(sep) if p.strip()]
    if "," in text and len(text) < 400:
        return [p.strip(" '\"") for p in text.split(",") if p.strip(" '\"")]
    return [text]


def strip_gutenberg_boilerplate(text: str) -> str:
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    text = str(text)
    if not text or text.lower() == "nan":
        return ""
    start = GUTENBERG_START_RE.search(text)
    if start:
        text = text[start.end() :]
    end = GUTENBERG_END_RE.search(text)
    if end:
        text = text[: end.start()]
    # Common leftover header cues
    text = re.sub(r"(?is)^\s*produced by .*?\n\n", "", text, count=1)
    return text.strip()


def is_fiction_book(genres: list[str]) -> bool:
    lowered = [g.lower().strip().replace("-", " ") for g in genres]
    if not lowered:
        return False
    if any(g in {"poetry", "plays", "drama"} for g in lowered):
        if "fiction" not in lowered and "novels" not in lowered:
            return False
    nonfic_hits = sum(
        1
        for g in lowered
        if g in NONFICTION_MARKERS or any(m in g for m in NONFICTION_MARKERS)
    )
    fic_hits = sum(
        1 for g in lowered if g in FICTION_MARKERS or any(m in g for m in FICTION_MARKERS)
    )
    if "non fiction" in lowered or "nonfiction" in lowered:
        if fic_hits <= 1:
            return False
    if nonfic_hits >= 2 and fic_hits == 0:
        return False
    if fic_hits == 0 and nonfic_hits >= 1:
        return False
    cfg = load_genre_config()
    mapped = [map_fine_to_coarse_label(g, cfg) for g in genres]
    mapped = [m for m in mapped if m]
    return bool(mapped)


def map_fine_to_coarse_label(fine: str, cfg: dict[str, Any] | None = None) -> str | None:
    cfg = cfg or load_genre_config()
    mapping = cfg.get("fine_to_coarse", {})
    if fine in mapping:
        return mapping[fine]
    # case-insensitive + simple aliases
    lowered = {k.lower(): v for k, v in mapping.items()}
    key = fine.lower().strip()
    if key in lowered:
        return lowered[key]
    # substring heuristics for Goodreads-style labels (often hyphenated)
    key_norm = key.replace("-", " ").replace("_", " ")
    heuristics = [
        (("science fiction", "sci fi", "scifi", "speculative fiction"), "science_fiction"),
        (("fantasy", "fairy", "myth"), "fantasy"),
        (("mystery", "crime", "detective", "noir"), "mystery_crime"),
        (("thriller", "suspense"), "thriller"),
        (("horror", "gothic"), "horror"),
        (("romance",), "romance"),
        (("historical fiction",), "historical"),
        (("comedy", "humor", "humour", "satire"), "comedy_satire"),
        (("adventure",), "adventure"),
        (("western", "war", "military"), "war_western"),
        (("dystopia", "apocalyptic", "time travel", "alternate"), "speculative"),
        (
            (
                "literary",
                "classics",
                "fiction",
                "novels",
                "literature",
                "young adult",
                "childrens",
                "children",
                "short stories",
            ),
            "literary_drama",
        ),
    ]
    # Prefer specific "historical fiction" over bare "historical"/"history"
    if "historical fiction" in key_norm:
        return "historical"
    if key_norm in {"history", "world history", "american history"}:
        return None
    for keys, coarse in heuristics:
        if any(k in key_norm for k in keys):
            if coarse == "science_fiction" and key_norm in {"science"}:
                return None
            if coarse == "historical" and "fiction" not in key_norm and key_norm == "historical":
                # ambiguous Goodreads "historical" tag on Gutenberg — keep only with fiction markers elsewhere
                return "historical"
            return coarse
    return None


def map_all_coarse_genres(genres: list[str], cfg: dict[str, Any] | None = None) -> list[str]:
    """Map all Goodreads tags to unique coarse genres (multi-label)."""
    cfg = cfg or load_genre_config()
    allowed = set(cfg["coarse_genres"])
    out: list[str] = []
    seen: set[str] = set()
    for g in genres:
        coarse = map_fine_to_coarse_label(g, cfg)
        if not coarse or coarse not in allowed or coarse in seen:
            continue
        seen.add(coarse)
        out.append(coarse)
    # Drop catch-all literary_drama when any more specific genre is present
    specific = [g for g in out if g != "literary_drama"]
    return specific if specific else out


def choose_primary_coarse(genres: list[str], cfg: dict[str, Any] | None = None) -> str | None:
    """Deprecated helper: prefer map_all_coarse_genres. Kept for compatibility."""
    mapped = map_all_coarse_genres(genres, cfg)
    if not mapped:
        return None
    # Prefer any specific genre over literary_drama
    specific = [g for g in mapped if g != "literary_drama"]
    return (specific or mapped)[0]


def split_into_chapters(text: str, min_chars: int = 800, max_chars: int = 4000) -> list[str]:
    cleaned = strip_gutenberg_boilerplate(text)
    if not cleaned:
        return []

    parts = CHAPTER_SPLIT_RE.split(cleaned)
    # re.split with capturing would keep delimiters; our pattern is non-capturing, so parts are bodies.
    # First part is often front matter — drop if short / TOC-like.
    chapters: list[str] = []
    for i, part in enumerate(parts):
        chunk = part.strip()
        if not chunk:
            continue
        if i == 0 and len(chunk) < min_chars * 2 and ("contents" in chunk.lower()[:500] or "chapter" in chunk.lower()[:300]):
            continue
        if len(chunk) < min_chars:
            continue
        # Cap length for classifier input
        if len(chunk) > max_chars:
            # keep beginning of chapter (often denser signal)
            chunk = chunk[:max_chars]
        chapters.append(chunk)

    # Fallback: fixed windows if no chapter headings found
    if not chapters:
        body = cleaned
        step = max_chars
        for start in range(0, len(body), step):
            window = body[start : start + max_chars].strip()
            if len(window) >= min_chars:
                chapters.append(window)
            if len(chapters) >= 12:
                break
    return chapters


def _pick_columns(df: pd.DataFrame) -> tuple[str, str, str | None]:
    cols = {c.lower(): c for c in df.columns}
    title_col = cols.get("title") or cols.get("book_title") or cols.get("name")
    text_col = cols.get("text") or cols.get("content") or cols.get("book") or cols.get("body")
    genre_col = (
        cols.get("genres")
        or cols.get("genre")
        or cols.get("labels")
        or cols.get("subjects")
    )
    if not title_col or not text_col:
        raise ValueError(f"Could not find title/text columns in {list(df.columns)}")
    return title_col, text_col, genre_col


def load_books_dataframe(
    dataset_dir: Path | None = None,
    max_books: int | None = None,
    *,
    usecols: list[str] | None = None,
) -> pd.DataFrame:
    root = resolve_kaggle_dataset_dir(dataset_dir)
    csv_path = find_books_csv(root)
    # Peek columns without loading the full 3GB+ file
    peek = pd.read_csv(csv_path, nrows=2)
    title_col, text_col, genre_col = _pick_columns(peek)
    cols = [title_col, text_col] + ([genre_col] if genre_col else [])
    if "Unnamed: 0" in peek.columns:
        cols = ["Unnamed: 0"] + cols

    frames = []
    seen = 0
    for chunk in pd.read_csv(csv_path, usecols=cols, chunksize=250):
        frames.append(chunk)
        seen += len(chunk)
        if max_books is not None and seen >= max_books:
            break
    df = pd.concat(frames, ignore_index=True)
    if max_books is not None:
        df = df.head(max_books)

    book_ids = df["Unnamed: 0"] if "Unnamed: 0" in df.columns else range(len(df))
    out = pd.DataFrame(
        {
            "book_id": list(book_ids),
            "title": df[title_col].astype(str),
            "text": df[text_col].astype(str),
            "genres_raw": df[genre_col] if genre_col else "[]",
        }
    )
    out["genres"] = out["genres_raw"].map(parse_genres)
    return out


def prepare_kaggle_chapter_dataset(
    *,
    max_books: int | None = None,
    max_chapters_per_book: int = 6,
    min_chars: int = 800,
    max_chars: int = 3500,
    test_size: float = 0.15,
    seed: int = 42,
    dataset_dir: Path | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], Path]:
    """Download/load Kaggle books, build chapter rows, book-level split, save JSONL."""
    print(
        f"Loading {'all' if max_books is None else max_books} books "
        "from Kaggle cache/download..."
    )
    books = load_books_dataframe(dataset_dir, max_books=max_books)
    print(f"Loaded {len(books)} books; splitting chapters...")
    rows = build_chapter_rows(
        books,
        max_chapters_per_book=max_chapters_per_book,
        min_chars=min_chars,
        max_chars=max_chars,
        seed=seed,
    )
    print(f"Prepared {len(rows)} chapter rows from {len({r['book_id'] for r in rows})} fiction books")
    train, test = book_level_split(rows, test_size=test_size, seed=seed)
    out = save_prepared_split(
        train,
        test,
        max_books=max_books,
        max_chapters_per_book=max_chapters_per_book,
    )
    print(f"Wrote split -> {out}")
    return train, test, out



def build_chapter_rows(
    books: pd.DataFrame,
    *,
    max_chapters_per_book: int = 8,
    min_chars: int = 800,
    max_chars: int = 3500,
    seed: int = 42,
) -> list[dict[str, Any]]:
    cfg = load_genre_config()
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    skipped = Counter()

    for rec in books.to_dict(orient="records"):
        genres = rec["genres"]
        if not is_fiction_book(genres):
            skipped["nonfiction_or_unmapped"] += 1
            continue
        labels = map_all_coarse_genres(genres, cfg)
        if not labels:
            skipped["no_primary"] += 1
            continue
        raw_text = rec.get("text")
        if raw_text is None or (isinstance(raw_text, float) and pd.isna(raw_text)):
            skipped["empty_text"] += 1
            continue
        chapters = split_into_chapters(str(raw_text), min_chars=min_chars, max_chars=max_chars)
        if not chapters:
            skipped["no_chapters"] += 1
            continue
        if len(chapters) > max_chapters_per_book:
            chapters = rng.sample(chapters, max_chapters_per_book)
        for idx, chapter in enumerate(chapters):
            rows.append(
                {
                    "book_id": int(rec["book_id"]),
                    "title": rec["title"],
                    "chapter_index": idx,
                    "text": chapter,
                    "labels": labels,
                    "book_genres": genres,
                }
            )
    print("skip_counts", dict(skipped))
    return rows


def book_level_split(
    rows: list[dict[str, Any]],
    *,
    test_size: float = 0.15,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    book_ids = sorted({r["book_id"] for r in rows})
    rng = random.Random(seed)
    rng.shuffle(book_ids)
    n_test = max(1, int(len(book_ids) * test_size))
    test_books = set(book_ids[:n_test])
    train = [r for r in rows if r["book_id"] not in test_books]
    test = [r for r in rows if r["book_id"] in test_books]
    return train, test


def load_prepared_split(prepared_dir: Path | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]] | None:
    out = prepared_dir or (project_root() / "data" / "genre_chapters")
    train_path = out / "train.jsonl"
    test_path = out / "test.jsonl"
    meta_path = out / "meta.json"
    if not (train_path.exists() and test_path.exists()):
        return None
    # Force rebuild if cached split is still single-label
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not meta.get("multilabel"):
            return None
        if meta.get("label_scheme") != "multilabel_drop_literary_when_specific_v2":
            return None

    def _read(path: Path) -> list[dict[str, Any]]:
        rows = []
        with path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if "labels" not in row:
                    return []  # signal invalid cache
                rows.append(row)
        return rows

    train = _read(train_path)
    test = _read(test_path)
    if not train or not test:
        return None
    return train, test


def save_prepared_split(
    train: list[dict[str, Any]],
    test: list[dict[str, Any]],
    out_dir: Path | None = None,
    *,
    max_books: int | None = None,
    max_chapters_per_book: int = 6,
) -> Path:
    out = out_dir or (project_root() / "data" / "genre_chapters")
    out.mkdir(parents=True, exist_ok=True)

    def _write(name: str, rows: list[dict[str, Any]]) -> None:
        path = out / name
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                payload = {
                    "book_id": r["book_id"],
                    "title": r["title"],
                    "chapter_index": r["chapter_index"],
                    "text": r["text"],
                    "labels": r["labels"],
                    "book_genres": r["book_genres"],
                }
                f.write(json.dumps(payload, ensure_ascii=False) + "\n")

    _write("train.jsonl", train)
    _write("test.jsonl", test)
    train_label_counts = Counter(lab for r in train for lab in r["labels"])
    test_label_counts = Counter(lab for r in test for lab in r["labels"])
    meta = {
        "train_chapters": len(train),
        "test_chapters": len(test),
        "train_books": len({r["book_id"] for r in train}),
        "test_books": len({r["book_id"] for r in test}),
        "label_counts_train": dict(train_label_counts),
        "label_counts_test": dict(test_label_counts),
        "avg_labels_per_chapter_train": (
            float(sum(len(r["labels"]) for r in train) / max(1, len(train)))
        ),
        "multilabel": True,
        "label_scheme": "multilabel_drop_literary_when_specific_v2",
        "notes": [
            "Chapter labels are multi-label, inherited from book-level Goodreads genres (noisy).",
            "Train/test split is by book_id to prevent chapter leakage.",
            "Texts: Project Gutenberg (public domain). Genres: Goodreads community labels.",
            "Kaggle dataset packaging claims CC0; document dual provenance for your course.",
        ],
        "max_books_requested": "all" if max_books is None else max_books,
        "max_chapters_per_book": max_chapters_per_book,
        "source": "kaggle:michaelrussell4/10000-books-and-their-genres-standardized",
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out

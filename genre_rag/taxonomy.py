from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def load_genre_config(path: Path | None = None) -> dict[str, Any]:
    cfg_path = path or (project_root() / "config" / "genres.json")
    with cfg_path.open(encoding="utf-8") as f:
        return json.load(f)


def map_fine_to_coarse(fine_genre: str, cfg: dict[str, Any] | None = None) -> str:
    cfg = cfg or load_genre_config()
    mapping = cfg["fine_to_coarse"]
    if fine_genre in mapping:
        return mapping[fine_genre]
    # soft fallback: lowercase key match
    lowered = {k.lower(): v for k, v in mapping.items()}
    return lowered.get(fine_genre.lower(), "literary_drama")

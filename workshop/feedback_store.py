"""Append-only JSONL feedback log for the workshop Streamlit apps."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

WORKSHOP_DIR = Path(__file__).resolve().parent
DEFAULT_FEEDBACK_PATH = WORKSHOP_DIR / "data" / "feedback.jsonl"


def feedback_path() -> Path:
    return DEFAULT_FEEDBACK_PATH


def ensure_feedback_file() -> Path:
    path = feedback_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def evidence_fingerprint(chunk_ids: list[str]) -> str:
    """Stable short id for which chunks grounded the answer."""
    joined = "|".join(sorted(chunk_ids))
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:16]


def append_feedback_record(record: dict[str, Any]) -> Path:
    """Append one JSON object as a line. Returns path written."""
    path = ensure_feedback_file()
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with path.open("a", encoding="utf-8") as f:
        f.write(line)
    return path


def load_feedback_rows(path: Path | None = None) -> list[dict[str, Any]]:
    """Load all feedback records from JSONL (ignores corrupt lines)."""
    p = path or feedback_path()
    if not p.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with p.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()

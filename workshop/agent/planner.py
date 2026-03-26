"""Rule-based planner for mode and retrieval strategy selection."""

from __future__ import annotations

import re
from typing import Any


def classify_query_mode(query: str) -> str:
    """Classify a query into one of: qa/research/clips/compare/learning_path."""
    normalized = query.lower().strip()

    compare_markers = ["compare", "difference", "versus", "vs", "how did", "in contrast"]
    clip_markers = ["find clips", "best moments", "timestamps", "clip", "exact moment"]
    learning_markers = ["learning path", "start with", "watch first", "beginner", "roadmap"]
    research_markers = [
        "themes",
        "recurring ideas",
        "what has the podcast said about",
        "research",
        "overview",
        "synthesize",
        "survey",
    ]

    if any(marker in normalized for marker in compare_markers):
        return "compare"
    if any(marker in normalized for marker in clip_markers):
        return "clips"
    if any(marker in normalized for marker in learning_markers):
        return "learning_path"
    if any(marker in normalized for marker in research_markers):
        return "research"
    return "qa"


def resolve_mode(mode: str, query: str) -> str:
    """Resolve UI mode string into an internal task type."""
    normalized_mode = (mode or "auto").lower().strip()
    mode_map = {
        "ask": "qa",
        "ask full episode": "full_episode",
        "ask_full_episode": "full_episode",
        "research": "research",
        "find clips": "clips",
        "find_clips": "clips",
        "find clips (multi-episode)": "clips_episodes",
        "find_clips_multi_episode": "clips_episodes",
        "compare": "compare",
        "versus": "compare_vs",
        "versus (multi-episode)": "compare_vs_multi",
        "learning path": "learning_path",
        "learning_path": "learning_path",
        "enhanced research": "research_enhanced",
        "enhanced_research": "research_enhanced",
        "auto": "auto",
    }
    resolved = mode_map.get(normalized_mode, "auto")
    return classify_query_mode(query) if resolved == "auto" else resolved


def _clean_compare_entity(raw: str) -> str:
    s = (raw or "").strip()
    s = re.sub(r"[\s\?\.!]+$", "", s)
    s = re.sub(r"^[\s\?\.!]+", "", s)
    return s.strip()


def extract_compare_entities(query: str) -> tuple[str | None, str | None]:
    """Extract two compared subjects from phrasing like 'Compare A with B', 'A vs B'."""
    q = (query or "").strip()
    if not q:
        return None, None

    patterns: list[tuple[str, int, int]] = [
        (r"(?i)compare\s+(.+?)\s+with\s+(.+?)(?:\s+over time)?\s*$", 1, 2),
        (r"(?i)compare\s+(.+?)\s+to\s+(.+?)(?:\s+over time)?\s*$", 1, 2),
        (r"(?i)compare\s+(.+?)\s+and\s+(.+?)\s*$", 1, 2),
        (r"(?i)^(.+?)\s+vs\.?\s+(.+?)\s*$", 1, 2),
        (r"(?i)^(.+?)\s+versus\s+(.+?)\s*$", 1, 2),
    ]
    for pat, gi_a, gi_b in patterns:
        m = re.match(pat, q)
        if m:
            a = _clean_compare_entity(m.group(gi_a))
            b = _clean_compare_entity(m.group(gi_b))
            if a and b:
                return a, b

    # Fallback: split on " vs " / " versus " in the middle of the string
    lower = q.lower()
    for sep in (" vs ", " versus "):
        if sep in lower:
            idx = lower.index(sep)
            left = _clean_compare_entity(q[:idx])
            right = _clean_compare_entity(q[idx + len(sep) :])
            if left and right:
                return left, right

    return None, None


def extract_filters(query: str) -> dict[str, Any]:
    """Extract lightweight metadata filters from query text."""
    filters: dict[str, Any] = {}

    speaker_match = re.search(r"(speaker|guest)\s*[:=]\s*([A-Za-z0-9 .'\-]+)", query, re.I)
    if speaker_match:
        filters["speaker"] = speaker_match.group(2).strip()

    episode_match = re.search(r"(episode|title)\s*[:=]\s*([A-Za-z0-9 .'\-]+)", query, re.I)
    if episode_match:
        filters["episode_title"] = episode_match.group(2).strip()

    return filters


def choose_retrieval_strategy(
    query: str,
    task_type: str,
    filters: dict[str, Any] | None = None,
) -> str:
    """Select retrieval strategy using pragmatic heuristics."""
    applied_filters = filters or {}
    if task_type == "clips_episodes":
        return (
            "metadata_filtered_hybrid_clips_episodes"
            if applied_filters
            else "hybrid_clips_episodes"
        )

    if task_type == "full_episode":
        return "full_episode"

    if applied_filters:
        return "metadata_filtered_hybrid"

    normalized = query.lower()
    exact_like = any(
        marker in normalized
        for marker in ["exact", "quote", "verbatim", "timestamp", "episode", "named", "specific"]
    )
    conceptual_like = any(
        marker in normalized
        for marker in ["why", "how", "theme", "pattern", "strategy", "mindset", "approach"]
    )

    if task_type in {"compare", "compare_vs", "compare_vs_multi", "clips", "research", "research_enhanced"}:
        return "hybrid"
    if exact_like and conceptual_like:
        return "hybrid"
    if exact_like:
        return "keyword"
    if conceptual_like:
        return "semantic"
    return "hybrid"

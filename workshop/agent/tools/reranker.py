"""Simple reranker: dedupe, merge adjacent, and sort."""

from __future__ import annotations

from agent.types import AgentHit


def _normalize_text(text: str) -> str:
    return " ".join((text or "").lower().split())


def dedupe_and_rerank_hits(hits: list[AgentHit], max_results: int = 10) -> list[AgentHit]:
    """Dedupe overlapping chunks and merge adjacent chunks in same episode."""
    deduped_by_text: dict[str, AgentHit] = {}
    for hit in hits:
        key = _normalize_text(hit.text[:240])
        existing = deduped_by_text.get(key)
        if not existing or hit.score > existing.score:
            deduped_by_text[key] = hit

    sorted_hits = sorted(deduped_by_text.values(), key=lambda item: item.score, reverse=True)

    merged: list[AgentHit] = []
    for hit in sorted_hits:
        if not merged:
            merged.append(hit)
            continue
        previous = merged[-1]
        same_episode = previous.episode_id == hit.episode_id
        timestamps_adjacent = (
            previous.timestamp_start is not None
            and hit.timestamp_start is not None
            and abs(previous.timestamp_start - hit.timestamp_start) <= 45
        )
        if same_episode and timestamps_adjacent:
            combined_text = f"{previous.text}\n{hit.text}"
            previous.text = combined_text[:1800]
            previous.score = max(previous.score, hit.score)
            if previous.timestamp_end is None:
                previous.timestamp_end = hit.timestamp_end
            elif hit.timestamp_end is not None:
                previous.timestamp_end = max(previous.timestamp_end, hit.timestamp_end)
            continue
        merged.append(hit)

    return merged[:max_results]

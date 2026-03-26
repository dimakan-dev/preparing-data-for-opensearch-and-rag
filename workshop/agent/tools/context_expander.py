"""Context expansion tool for retrieving nearby transcript chunks."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from opensearchpy import OpenSearch

from agent.config import resolve_chunk_index_name, resolve_opensearch_url
from agent.types import AgentHit


@lru_cache(maxsize=1)
def _get_opensearch_client() -> OpenSearch:
    return OpenSearch(resolve_opensearch_url(), use_ssl=True, timeout=100)


def _to_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _to_float(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _source_to_hit(source: dict[str, Any], score: Any, doc_id: str) -> AgentHit:
    return AgentHit(
        chunk_id=str(source.get("chunk_id") or doc_id),
        episode_id=source.get("url") or source.get("youtube_url") or source.get("title", "unknown_episode"),
        episode_title=source.get("title", "Unknown"),
        speaker=source.get("speaker"),
        timestamp_start=_to_int(source.get("timestamp")),
        timestamp_end=_to_int(source.get("timestamp_end")),
        text=source.get("content", ""),
        score=_to_float(score),
        metadata=source,
    )


def expand_hit_context(
    hit: AgentHit, before: int = 1, after: int = 1
) -> tuple[list[AgentHit], dict[str, Any]]:
    """Fetch nearby chunks for a hit using timestamp and episode metadata.

    Returns hits and the OpenSearch request body used (for debug).
    """
    client = _get_opensearch_client()
    index_name = resolve_chunk_index_name()
    window = max(before, after, 1) * 90

    filters: list[dict[str, Any]] = []
    if hit.episode_title and hit.episode_title != "Unknown":
        filters.append({"match_phrase": {"title": hit.episode_title}})
    if hit.timestamp_start is not None:
        filters.append(
            {
                "range": {
                    "timestamp": {
                        "gte": max(0, hit.timestamp_start - window),
                        "lte": hit.timestamp_start + window,
                    }
                }
            }
        )

    if filters:
        body = {
            "size": 1 + before + after,
            "query": {"bool": {"filter": filters}},
            "sort": [{"timestamp": {"order": "asc"}}],
        }
    else:
        body = {
            "size": 1 + before + after,
            "query": {
                "bool": {
                    "must": [
                        {
                            "match_phrase": {
                                "content": hit.text[:160],
                            }
                        }
                    ]
                }
            },
        }

    debug = {
        "index": index_name,
        "body": body,
        "anchor": {
            "episode_title": hit.episode_title,
            "chunk_id": hit.chunk_id,
            "timestamp_start": hit.timestamp_start,
        },
    }

    response = client.search(index=index_name, body=body)
    expanded_hits: list[AgentHit] = []
    for item in response.get("hits", {}).get("hits", []):
        expanded_hits.append(
            _source_to_hit(item.get("_source", {}), item.get("_score", 0.0), item.get("_id", ""))
        )
    return expanded_hits, debug

"""Episode metadata lookup tool."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from opensearchpy import OpenSearch

from agent.config import resolve_chunk_index_name, resolve_opensearch_url


@lru_cache(maxsize=1)
def _get_opensearch_client() -> OpenSearch:
    return OpenSearch(resolve_opensearch_url(), use_ssl=True, timeout=100)


def lookup_episode_metadata(
    episode_ids: list[str], episode_titles: list[str]
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Fetch and return a metadata map keyed by episode id, plus OpenSearch debug payload."""
    if not episode_ids and not episode_titles:
        return {}, {"note": "No OpenSearch call — no episode ids or titles to resolve.", "opensearch": None}

    client = _get_opensearch_client()
    index_name = resolve_chunk_index_name()
    should_filters: list[dict[str, Any]] = []
    if episode_ids:
        should_filters.append({"terms": {"url.keyword": episode_ids}})
    if episode_titles:
        for title in episode_titles:
            should_filters.append({"match_phrase": {"title": title}})

    body = {
        "size": max(10, len(episode_ids) + len(episode_titles)),
        "query": {"bool": {"should": should_filters, "minimum_should_match": 1}},
    }
    debug = {"index": index_name, "body": body}
    response = client.search(index=index_name, body=body)

    metadata: dict[str, dict[str, Any]] = {}
    for item in response.get("hits", {}).get("hits", []):
        source = item.get("_source", {})
        episode_id = source.get("url") or source.get("youtube_url") or source.get("title")
        if not episode_id or episode_id in metadata:
            continue
        metadata[episode_id] = {
            "title": source.get("title"),
            "guest": source.get("guest"),
            "published_date": source.get("pub_date"),
            "tags": source.get("tags") or source.get("topics"),
            "description": source.get("description"),
            "url": source.get("url"),
            "youtube_url": source.get("youtube_url"),
            "image_url": source.get("image_url") or source.get("img_url"),
        }
    return metadata, debug

"""Transcript search tool wrapping existing OpenSearch retrieval patterns."""

from __future__ import annotations

import hashlib
import os
import re
import sys
from functools import lru_cache
from typing import Any

from langchain_community.vectorstores import OpenSearchVectorSearch
from langchain_huggingface import HuggingFaceEmbeddings
from opensearchpy import OpenSearch

from agent.config import resolve_chunk_index_name, resolve_opensearch_url
from agent.types import AgentHit


def _sentence_transformer_init_kwargs() -> dict[str, Any]:
    """Kwargs for SentenceTransformer via HuggingFaceEmbeddings.model_kwargs.

    PyTorch + SentenceTransformers can leave weights on the ``meta`` device when
    ``low_cpu_mem_usage`` is used; ``.to(device)`` then raises. Disabling that
    avoids the failure.

    On Apple Silicon, defaulting to ``cpu`` avoids MPS + meta edge cases; override with
    ``WORKSHOP_EMBEDDING_DEVICE`` or ``EMBEDDING_DEVICE`` (e.g. ``mps``, ``cuda:0``).
    """
    inner: dict[str, Any] = {"low_cpu_mem_usage": False}
    out: dict[str, Any] = {"model_kwargs": inner}
    explicit = (os.environ.get("WORKSHOP_EMBEDDING_DEVICE") or os.environ.get("EMBEDDING_DEVICE") or "").strip()
    if explicit:
        out["device"] = explicit.lower()
    elif sys.platform == "darwin":
        out["device"] = "cpu"
    return out


@lru_cache(maxsize=1)
def _get_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(model_kwargs=_sentence_transformer_init_kwargs())


@lru_cache(maxsize=1)
def _get_vector_search() -> OpenSearchVectorSearch:
    return OpenSearchVectorSearch(
        index_name=resolve_chunk_index_name(),
        embedding_function=_get_embeddings(),
        opensearch_url=resolve_opensearch_url(),
    )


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


def _episode_id_from_metadata(metadata: dict[str, Any]) -> str:
    return (
        metadata.get("url")
        or metadata.get("youtube_url")
        or metadata.get("youtube_video_id")
        or metadata.get("title")
        or "unknown_episode"
    )


def _to_hit_from_langchain(doc: Any, score: Any) -> AgentHit:
    metadata = doc.metadata or {}
    text = doc.page_content or ""
    timestamp_start = _to_int(metadata.get("timestamp_start") or metadata.get("timestamp"))
    timestamp_end = _to_int(metadata.get("timestamp_end"))
    chunk_id = (
        str(metadata.get("chunk_id"))
        if metadata.get("chunk_id")
        else str(metadata.get("_id") or hashlib.sha1(text.encode("utf-8")).hexdigest()[:16])
    )
    return AgentHit(
        chunk_id=chunk_id,
        episode_id=_episode_id_from_metadata(metadata),
        episode_title=metadata.get("title", "Unknown"),
        speaker=metadata.get("speaker"),
        timestamp_start=timestamp_start,
        timestamp_end=timestamp_end,
        text=text,
        score=_to_float(score),
        metadata=metadata,
    )


def _to_hit_from_source(source: dict[str, Any], score: Any, doc_id: str) -> AgentHit:
    text = source.get("content", "")
    return AgentHit(
        chunk_id=doc_id,
        episode_id=_episode_id_from_metadata(source),
        episode_title=source.get("title", "Unknown"),
        speaker=source.get("speaker"),
        timestamp_start=_to_int(source.get("timestamp_start") or source.get("timestamp")),
        timestamp_end=_to_int(source.get("timestamp_end")),
        text=text,
        score=_to_float(score),
        metadata=source,
    )


# Phrases removed before token filtering (longest first so "find clips about" wins over "find clips").
_CLIP_BOILERPLATE_PHRASES: tuple[str, ...] = tuple(
    sorted(
        {
            "find clips about",
            "find clip about",
            "clips about",
            "clip about",
            "find clips",
            "find clip",
            "best moments",
            "exact moment",
            "exact moments",
            "timestamps",
        },
        key=len,
        reverse=True,
    )
)

# Tokens dropped after phrase stripping (generic English + clip UI copy).
_CLIP_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "about",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "best",
        "by",
        "can",
        "clip",
        "clips",
        "could",
        "episode",
        "episodes",
        "exact",
        "find",
        "for",
        "from",
        "get",
        "give",
        "got",
        "how",
        "i",
        "if",
        "in",
        "is",
        "it",
        "its",
        "just",
        "like",
        "looking",
        "me",
        "moment",
        "moments",
        "my",
        "of",
        "on",
        "only",
        "or",
        "our",
        "podcast",
        "regarding",
        "search",
        "segment",
        "segments",
        "show",
        "some",
        "talk",
        "tell",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "timestamp",
        "timestamps",
        "to",
        "video",
        "videos",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
    }
)


def clips_keyword_query(query: str) -> str:
    """Strip clip-mode UI phrasing so keyword search targets the topic (e.g. Qdrant), not words like *find*."""
    if not (query and query.strip()):
        return query
    lowered = query.lower()
    for phrase in _CLIP_BOILERPLATE_PHRASES:
        lowered = lowered.replace(phrase, " ")
    tokens = re.findall(r"[a-z0-9][a-z0-9\-]*", lowered)
    significant = [t for t in tokens if t not in _CLIP_STOPWORDS and len(t) > 1]
    if not significant:
        return query.strip()
    return " ".join(significant)


def _apply_filters(hits: list[AgentHit], filters: dict[str, Any] | None) -> list[AgentHit]:
    if not filters:
        return hits

    filtered: list[AgentHit] = []
    speaker_filter = str(filters.get("speaker", "")).lower().strip()
    episode_filter = str(filters.get("episode_title", "")).lower().strip()
    for hit in hits:
        if speaker_filter and speaker_filter not in str(hit.speaker or "").lower():
            continue
        if episode_filter and episode_filter not in str(hit.episode_title).lower():
            continue
        filtered.append(hit)
    return filtered


def _run_semantic_search(query: str, top_k: int) -> list[AgentHit]:
    vector_search = _get_vector_search()
    results = vector_search.similarity_search_with_score(
        query,
        vector_field="content_vector",
        text_field="content",
        metadata_field="*",
        k=top_k,
    )
    return [_to_hit_from_langchain(doc, score) for doc, score in results]


def _keyword_search_body(
    query: str,
    top_k: int,
    filters: dict[str, Any] | None = None,
    *,
    include_episode_aggs: bool = False,
    collapse_on_title_keyword: bool = False,
) -> dict[str, Any]:
    must_clauses: list[dict[str, Any]] = [
        {
            "multi_match": {
                "query": query,
                "fields": ["content^3", "title^2", "description", "speaker"],
                "type": "best_fields",
            }
        }
    ]
    filter_clauses: list[dict[str, Any]] = []
    if filters:
        if filters.get("speaker"):
            filter_clauses.append({"match_phrase": {"speaker": filters["speaker"]}})
        if filters.get("episode_title"):
            filter_clauses.append({"match_phrase": {"title": filters["episode_title"]}})

    body: dict[str, Any] = {
        "size": top_k,
        "query": {"bool": {"must": must_clauses, "filter": filter_clauses}},
    }
    if collapse_on_title_keyword:
        body["collapse"] = {"field": "title.keyword"}
    if include_episode_aggs:
        body["aggs"] = {
            "distinct_titles": {
                "terms": {"field": "title.keyword", "size": 100},
            }
        }
    return body


def _normalize_episode_title(title: str | None) -> str:
    """Align hit titles with terms agg bucket keys (whitespace-normalized)."""
    if not title:
        return "Unknown"
    return " ".join(str(title).strip().split())


def _parse_distinct_title_buckets(response: dict[str, Any]) -> list[dict[str, Any]]:
    buckets = (
        response.get("aggregations", {})
        .get("distinct_titles", {})
        .get("buckets", [])
    )
    return [
        {"key": b.get("key"), "doc_count": int(b.get("doc_count", 0) or 0)}
        for b in buckets
        if b.get("key") is not None
    ]


def _diversify_hits_by_episode_agg(
    hits: list[AgentHit],
    agg_buckets: list[dict[str, Any]],
    top_k: int,
) -> list[AgentHit]:
    """Round-robin top chunks across episodes, following keyword terms agg order (doc_count)."""
    if not hits or top_k <= 0:
        return []
    if not agg_buckets:
        return hits[:top_k]

    order = [_normalize_episode_title(str(b["key"])) for b in agg_buckets]
    by_title: dict[str, list[AgentHit]] = {}
    for hit in hits:
        title = _normalize_episode_title(hit.episode_title)
        by_title.setdefault(title, []).append(hit)
    for lst in by_title.values():
        lst.sort(key=lambda item: item.score, reverse=True)

    seen = set(order)
    extra = sorted(
        (t for t in by_title if t not in seen),
        key=lambda t: by_title[t][0].score if by_title[t] else 0.0,
        reverse=True,
    )
    full_order = order + extra

    ptr: dict[str, int] = {t: 0 for t in by_title}
    out: list[AgentHit] = []
    while len(out) < top_k:
        progressed = False
        for title in full_order:
            if len(out) >= top_k:
                break
            lst = by_title.get(title, [])
            i = ptr.get(title, 0)
            if i < len(lst):
                out.append(lst[i])
                ptr[title] = i + 1
                progressed = True
        if not progressed:
            break
    return out


def _describe_semantic_search_request(query: str, top_k: int) -> dict[str, Any]:
    """Structured stand-in for the LangChain vector similarity call (exact kNN body is internal)."""
    return {
        "api": "langchain_community.vectorstores.OpenSearchVectorSearch.similarity_search_with_score",
        "index": resolve_chunk_index_name(),
        "parameters": {
            "vector_field": "content_vector",
            "text_field": "content",
            "metadata_field": "*",
            "k": top_k,
            "query_text": query,
        },
        "note": "Exact kNN JSON is generated by LangChain using HuggingFaceEmbeddings + OpenSearch.",
    }


def _run_keyword_search(
    query: str,
    top_k: int,
    filters: dict[str, Any] | None = None,
) -> list[AgentHit]:
    client = _get_opensearch_client()
    body = _keyword_search_body(query, top_k, filters)
    response = client.search(index=resolve_chunk_index_name(), body=body)
    results: list[AgentHit] = []
    for item in response.get("hits", {}).get("hits", []):
        results.append(_to_hit_from_source(item.get("_source", {}), item.get("_score", 0.0), item.get("_id", "")))
    return results


def _run_keyword_search_with_episode_aggs(
    query: str,
    top_k: int,
    filters: dict[str, Any] | None = None,
    *,
    collapse_per_episode: bool = False,
) -> tuple[list[AgentHit], list[dict[str, Any]]]:
    client = _get_opensearch_client()
    body = _keyword_search_body(
        query,
        top_k,
        filters,
        include_episode_aggs=True,
        collapse_on_title_keyword=collapse_per_episode,
    )
    response = client.search(index=resolve_chunk_index_name(), body=body)
    results: list[AgentHit] = []
    for item in response.get("hits", {}).get("hits", []):
        results.append(_to_hit_from_source(item.get("_source", {}), item.get("_score", 0.0), item.get("_id", "")))
    return results, _parse_distinct_title_buckets(response)


def _hybrid_clips_episodes_core(
    *,
    semantic_query: str,
    keyword_query: str,
    filters: dict[str, Any] | None,
    top_k: int,
    metadata_filtered: bool,
) -> tuple[list[AgentHit], list[dict[str, Any]], dict[str, Any]]:
    """Semantic + keyword (collapsed per episode) + terms aggs + round-robin diversification.

    Same pipeline as ``hybrid_clips_episodes`` / ``metadata_filtered_hybrid_clips_episodes`` in
    :func:`search_transcripts`, extracted for reuse (e.g. Versus multi-episode).
    """
    normalized_top_k = max(1, int(top_k))
    kw_leg_filters = filters if metadata_filtered else None
    semantic_pool = max(48, normalized_top_k * 6)
    keyword_collapse_size = min(100, max(normalized_top_k * 4, 32))
    strategy_name = (
        "metadata_filtered_hybrid_clips_episodes"
        if metadata_filtered
        else "hybrid_clips_episodes"
    )
    dbg: dict[str, Any] = {
        "strategy": strategy_name,
        "semantic_query": semantic_query,
        "keyword_query": keyword_query,
        "queries": [
            {
                "label": "semantic_vector_similarity",
                "description": _describe_semantic_search_request(semantic_query, semantic_pool),
            },
            {
                "label": "keyword_multi_match_with_episode_aggs",
                "body": _keyword_search_body(
                    keyword_query,
                    keyword_collapse_size,
                    kw_leg_filters,
                    include_episode_aggs=True,
                    collapse_on_title_keyword=True,
                ),
            },
        ],
        "merge": (
            "Hybrid merges semantic + keyword (collapsed) hits with per-rank score boost; no pre-diversity "
            "score cap so episodes from the keyword leg are not dropped before round-robin."
        ),
        "diversify": (
            "Round-robin re-ranks merged hits using distinct_titles terms aggregation order (title.keyword) "
            "so clip candidates span multiple episodes."
        ),
    }
    semantic_hits = _run_semantic_search(semantic_query, semantic_pool)
    keyword_hits, agg_buckets = _run_keyword_search_with_episode_aggs(
        keyword_query,
        keyword_collapse_size,
        kw_leg_filters,
        collapse_per_episode=True,
    )
    merged = _merge_hybrid_hits(semantic_hits, keyword_hits, result_cap=None)
    merged = _apply_filters(merged, filters)
    dbg["distinct_episodes_keyword_agg"] = agg_buckets
    diversified = _diversify_hits_by_episode_agg(merged, agg_buckets, normalized_top_k)
    return diversified, agg_buckets, dbg


def _merge_hybrid_hits(
    semantic_hits: list[AgentHit],
    keyword_hits: list[AgentHit],
    result_cap: int | None,
) -> list[AgentHit]:
    """Merge keyword + semantic hits. If ``result_cap`` is None, keep the full merged pool (for episode diversification)."""
    by_key: dict[str, AgentHit] = {}
    for rank, hit in enumerate(keyword_hits):
        key = f"{hit.episode_id}:{hit.chunk_id}"
        boosted_score = hit.score + (1.0 / (rank + 1))
        if key not in by_key or boosted_score > by_key[key].score:
            hit.score = boosted_score
            by_key[key] = hit

    for rank, hit in enumerate(semantic_hits):
        key = f"{hit.episode_id}:{hit.chunk_id}"
        boosted_score = hit.score + (1.0 / (rank + 1))
        if key not in by_key or boosted_score > by_key[key].score:
            hit.score = boosted_score
            by_key[key] = hit

    merged = sorted(by_key.values(), key=lambda item: item.score, reverse=True)
    if result_cap is None:
        return merged
    return merged[:result_cap]


def search_transcripts(
    query: str,
    retrieval_strategy: str,
    filters: dict[str, Any] | None = None,
    top_k: int = 8,
    task_type: str | None = None,
) -> tuple[list[AgentHit], dict[str, Any]]:
    """Search transcript chunks with a selected retrieval strategy.

    For ``task_type`` ``clips``, the keyword ``multi_match`` uses a topic-only query (see ``clips_keyword_query``)
    so generic words like *find* do not dominate scoring; semantic search still uses the full ``query``.

    ``hybrid_clips_episodes`` / ``metadata_filtered_hybrid_clips_episodes`` use keyword ``collapse`` on
    ``title.keyword`` (one best chunk per episode), a ``terms`` aggregation for debug, merge **without** a
    pre-diversity score cap so cross-episode keyword hits are not dropped, then round-robin so clip candidates
    span episodes.

    Returns hits plus an OpenSearch debug payload (exact bool query for keyword; semantic described).
    """
    strategy = (retrieval_strategy or "hybrid").lower()
    normalized_top_k = max(1, int(top_k))
    index_name = resolve_chunk_index_name()
    keyword_query = (
        clips_keyword_query(query) if (task_type or "").lower() == "clips" else query
    )

    def _base_debug() -> dict[str, Any]:
        out: dict[str, Any] = {"index": index_name, "strategy": strategy, "queries": []}
        if keyword_query != query:
            out["keyword_query"] = keyword_query
        return out

    if strategy == "keyword":
        dbg = _base_debug()
        dbg["queries"].append(
            {
                "label": "keyword_multi_match",
                "body": _keyword_search_body(keyword_query, normalized_top_k, filters),
            }
        )
        hits = _apply_filters(_run_keyword_search(keyword_query, normalized_top_k, filters), filters)
        return hits, dbg

    if strategy == "semantic":
        dbg = _base_debug()
        dbg["queries"].append(
            {"label": "semantic_vector_similarity", "description": _describe_semantic_search_request(query, normalized_top_k)}
        )
        hits = _apply_filters(_run_semantic_search(query, normalized_top_k), filters)
        return hits, dbg

    if strategy in {"hybrid", "metadata_filtered_hybrid"}:
        kw_filters = filters if strategy == "metadata_filtered_hybrid" else None
        dbg = _base_debug()
        dbg["queries"].append(
            {
                "label": "semantic_vector_similarity",
                "description": _describe_semantic_search_request(query, normalized_top_k * 2),
            }
        )
        dbg["queries"].append(
            {
                "label": "keyword_multi_match",
                "body": _keyword_search_body(keyword_query, normalized_top_k * 2, kw_filters),
            }
        )
        dbg["merge"] = (
            "Hybrid merges semantic + keyword hits with per-rank score boost, applies post-filters, then truncates to top_k."
        )
        semantic_hits = _run_semantic_search(query, normalized_top_k * 2)
        keyword_hits = _run_keyword_search(keyword_query, normalized_top_k * 2, kw_filters)
        merged = _merge_hybrid_hits(semantic_hits, keyword_hits, normalized_top_k * 2)
        merged = _apply_filters(merged, filters)
        return merged[:normalized_top_k], dbg

    if strategy in {"hybrid_clips_episodes", "metadata_filtered_hybrid_clips_episodes"}:
        diversified, agg_buckets, leg_dbg = _hybrid_clips_episodes_core(
            semantic_query=query,
            keyword_query=keyword_query,
            filters=filters,
            top_k=normalized_top_k,
            metadata_filtered=(strategy == "metadata_filtered_hybrid_clips_episodes"),
        )
        dbg = _base_debug()
        dbg["queries"] = leg_dbg["queries"]
        dbg["merge"] = leg_dbg["merge"]
        dbg["diversify"] = leg_dbg["diversify"]
        dbg["distinct_episodes_keyword_agg"] = agg_buckets
        return diversified, dbg

    # Safe fallback for unknown strategy
    dbg = _base_debug()
    dbg["queries"].append(
        {"label": "semantic_vector_similarity", "description": _describe_semantic_search_request(query, normalized_top_k)}
    )
    hits = _apply_filters(_run_semantic_search(query, normalized_top_k), filters)
    return hits, dbg


def _title_filter_clause(title: str) -> dict[str, Any]:
    """Filter for a single episode. ``title.keyword`` ignores values above 256 chars."""
    t = _normalize_episode_title(title)
    if len(t) <= 256:
        return {"term": {"title.keyword": t}}
    return {"match_phrase": {"title": t}}


def fetch_all_chunks_for_episode(title: str) -> tuple[list[AgentHit], dict[str, Any]]:
    """Return every indexed chunk for an episode, sorted by ``timestamp`` ascending."""
    client = _get_opensearch_client()
    index_name = resolve_chunk_index_name()
    body: dict[str, Any] = {
        "size": 10000,
        "query": {"bool": {"filter": [_title_filter_clause(title)]}},
        "sort": [{"timestamp": {"order": "asc", "missing": "_last"}}],
    }
    debug = {"index": index_name, "label": "full_episode_all_chunks", "body": body}
    response = client.search(index=index_name, body=body)
    results: list[AgentHit] = []
    for item in response.get("hits", {}).get("hits", []):
        results.append(
            _to_hit_from_source(item.get("_source", {}), item.get("_score", 0.0), item.get("_id", ""))
        )
    return results, debug


def search_full_episode(
    query: str,
    filters: dict[str, Any] | None = None,
    top_k: int = 8,
) -> tuple[list[AgentHit], dict[str, Any]]:
    """Discover the target episode, then retrieve all chunks in chronological order.

    If ``filters`` contains ``episode_title`` (from ``episode:`` / ``title:`` in the query), that
    episode is loaded directly. Otherwise the top merged hybrid hit picks the episode (same idea as
    high-recall retrieval, then full-corpus read for one show).
    """
    applied = filters or {}
    index_name = resolve_chunk_index_name()
    dbg: dict[str, Any] = {
        "index": index_name,
        "strategy": "full_episode",
        "phases": [],
    }

    explicit = applied.get("episode_title")
    if explicit:
        target_title = _normalize_episode_title(explicit)
        dbg["phases"].append({"step": "episode_from_query_filter", "title": target_title})
    else:
        normalized_top_k = max(3, min(int(top_k), 16))
        semantic_hits = _run_semantic_search(query, normalized_top_k * 2)
        keyword_hits = _run_keyword_search(query, normalized_top_k * 2, None)
        merged = _merge_hybrid_hits(semantic_hits, keyword_hits, normalized_top_k * 2)
        merged = _apply_filters(merged, applied)
        if not merged:
            dbg["phases"].append({"step": "discovery_hybrid", "note": "no_hits"})
            return [], dbg
        best = merged[0]
        target_title = _normalize_episode_title(best.episode_title)
        dbg["phases"].append(
            {
                "step": "discovery_hybrid_top_hit",
                "chosen_episode_title": target_title,
                "anchor_chunk_id": best.chunk_id,
                "queries": [
                    _describe_semantic_search_request(query, normalized_top_k * 2),
                    {
                        "label": "keyword_multi_match",
                        "body": _keyword_search_body(query, normalized_top_k * 2, None),
                    },
                ],
            }
        )

    all_hits, fetch_dbg = fetch_all_chunks_for_episode(target_title)
    dbg["phases"].append(fetch_dbg)
    dbg["full_episode_chunk_count"] = len(all_hits)
    dbg["full_episode_title_resolved"] = target_title
    if not all_hits:
        dbg["note"] = (
            "No chunks matched the resolved title in OpenSearch — check title.keyword / ingestion."
        )
    return all_hits, dbg


def _tag_hit_leg(hit: AgentHit, leg: str) -> AgentHit:
    md = dict(hit.metadata or {})
    md["compare_vs_leg"] = leg
    hit.metadata = md
    return hit


def search_compare_vs_triple(
    query: str,
    entity_a: str,
    entity_b: str,
    filters: dict[str, Any] | None,
    top_k: int,
) -> tuple[list[AgentHit], dict[str, Any]]:
    """Run keyword multi_match for A, keyword multi_match for B, and semantic search on the full query.

    Hits are tagged with ``metadata[\"compare_vs_leg\"]`` in ``keyword_a``, ``keyword_b``, ``semantic``.
    """
    normalized_top_k = max(1, int(top_k))
    index_name = resolve_chunk_index_name()
    dbg: dict[str, Any] = {
        "index": index_name,
        "strategy": "compare_vs_triple",
        "queries": [],
    }

    kw_a = _apply_filters(
        _run_keyword_search(entity_a, normalized_top_k, filters),
        filters,
    )
    kw_b = _apply_filters(
        _run_keyword_search(entity_b, normalized_top_k, filters),
        filters,
    )
    sem = _apply_filters(
        _run_semantic_search(query, normalized_top_k),
        filters,
    )

    dbg["queries"].append(
        {
            "label": "keyword_multi_match",
            "side": "A",
            "entity": entity_a,
            "body": _keyword_search_body(entity_a, normalized_top_k, filters),
        }
    )
    dbg["queries"].append(
        {
            "label": "keyword_multi_match",
            "side": "B",
            "entity": entity_b,
            "body": _keyword_search_body(entity_b, normalized_top_k, filters),
        }
    )
    dbg["queries"].append(
        {
            "label": "semantic_vector_similarity",
            "description": _describe_semantic_search_request(query, normalized_top_k),
        }
    )
    dbg["merge"] = (
        "Versus mode: independent keyword legs for each entity plus semantic retrieval on the full question; "
        "pools are concatenated before expansion/dedupe."
    )

    merged: list[AgentHit] = []
    for hit in kw_a:
        merged.append(_tag_hit_leg(hit, "keyword_a"))
    for hit in kw_b:
        merged.append(_tag_hit_leg(hit, "keyword_b"))
    for hit in sem:
        merged.append(_tag_hit_leg(hit, "semantic"))

    return merged, dbg


def search_compare_vs_triple_multi_episode(
    query: str,
    entity_a: str,
    entity_b: str,
    filters: dict[str, Any] | None,
    top_k: int,
) -> tuple[list[AgentHit], dict[str, Any]]:
    """Versus with the same per-leg pipeline as *Find Clips (multi-episode)*.

    Each leg runs hybrid semantic + keyword (``title.keyword`` collapse, terms aggs, round-robin)
    so keyword-style matches for ``entity_a`` / ``entity_b`` (and for the full question on the
    semantic leg) can surface **multiple episodes** per subject.

    Legs: ``keyword_a`` (semantic+keyword on A), ``keyword_b`` (on B), ``semantic`` (on full query).
    """
    index_name = resolve_chunk_index_name()
    merged: list[AgentHit] = []
    legs_debug: list[dict[str, Any]] = []

    legs_spec: list[tuple[str, str, str, str]] = [
        ("keyword_a", "A", entity_a, entity_a),
        ("keyword_b", "B", entity_b, entity_b),
        ("semantic", "full_question", query, query),
    ]
    for leg_id, label, sem_q, kw_q in legs_spec:
        _hits, _agg_buckets, leg_dbg = _hybrid_clips_episodes_core(
            semantic_query=sem_q,
            keyword_query=kw_q,
            filters=filters,
            top_k=top_k,
            metadata_filtered=False,
        )
        leg_dbg["compare_vs_leg"] = leg_id
        leg_dbg["leg_label"] = label
        legs_debug.append(leg_dbg)
        for h in _hits:
            merged.append(_tag_hit_leg(h, leg_id))

    dbg: dict[str, Any] = {
        "index": index_name,
        "strategy": "compare_vs_triple_multi_episode",
        "legs": legs_debug,
        "merge": (
            "Versus (multi-episode): three hybrid legs (semantic + keyword collapsed + terms aggs + "
            "round-robin), one focused on each subject and one on the full comparison question."
        ),
    }
    return merged, dbg

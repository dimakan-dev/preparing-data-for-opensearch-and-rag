"""ADK agent with OpenSearch RAG tool for podcast transcript search."""

import os
import re
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from typing import Any

from dotenv import load_dotenv
from google.adk.agents import Agent
from langchain_community.vectorstores import OpenSearchVectorSearch
from langchain_huggingface import HuggingFaceEmbeddings
from opensearchpy import OpenSearch

load_dotenv()


def _get_base_episode_url(metadata: dict) -> str:
    """Get the base episode URL (without timestamp) for uniqueness."""
    base_url = metadata.get("url")
    if base_url and base_url != "N/A":
        return base_url
    youtube_url = metadata.get("youtube_url")
    if youtube_url:
        return youtube_url
    youtube_video_id = metadata.get("youtube_video_id")
    if youtube_video_id:
        return f"https://youtu.be/{youtube_video_id}"
    return "N/A"


def _construct_episode_url(metadata: dict) -> str:
    """Construct episode URL with timestamp support."""
    timestamp = metadata.get("timestamp")
    youtube_video_id = metadata.get("youtube_video_id")
    if timestamp is not None and youtube_video_id:
        try:
            timestamp_int = int(timestamp)
            return f"https://youtu.be/{youtube_video_id}?t={timestamp_int}"
        except (ValueError, TypeError):
            pass
    return _get_base_episode_url(metadata)


@lru_cache(maxsize=1)
def _get_vector_search() -> OpenSearchVectorSearch:
    """Initialize and cache the OpenSearch vector search connection."""
    opensearch_url = os.getenv("OPENSEARCH_SERVICE_URI")
    base_index_name = os.getenv("INDEX_NAME")
    index_name_with_timestamps = os.getenv("INDEX_NAME_WITH_TIMESTAMPS")
    if index_name_with_timestamps:
        index_name = index_name_with_timestamps
    elif base_index_name:
        index_name = f"{base_index_name}_timestamps"
    else:
        raise ValueError("OPENSEARCH_SERVICE_URI and INDEX_NAME must be set in .env")
    if not opensearch_url or not index_name:
        raise ValueError("OPENSEARCH_SERVICE_URI and INDEX_NAME must be set in .env")
    embeddings = HuggingFaceEmbeddings()
    return OpenSearchVectorSearch(
        index_name=index_name,
        embedding_function=embeddings,
        opensearch_url=opensearch_url,
    )


@lru_cache(maxsize=1)
def _get_opensearch_client() -> OpenSearch:
    """Initialize and cache the OpenSearch client."""
    opensearch_url = os.getenv("OPENSEARCH_SERVICE_URI")
    if not opensearch_url:
        raise ValueError("OPENSEARCH_SERVICE_URI must be set in .env")
    return OpenSearch(opensearch_url, use_ssl=True, timeout=100)


def _resolve_graph_index_name(
    env_var: str, fallback_suffix: str, base_index_name: str | None = None
) -> str:
    """Resolve graph index names with env override and safe defaults."""
    env_value = os.getenv(env_var)
    if env_value:
        return env_value
    if not base_index_name:
        base_index_name = os.getenv("INDEX_NAME")
    if not base_index_name:
        raise ValueError("INDEX_NAME must be set in .env")
    return f"{base_index_name}_{fallback_suffix}"


def _classify_graph_intent(question: str) -> str:
    """Classify relational question intent for graph retrieval."""
    normalized = question.lower()
    if "compare" in normalized and ("over time" in normalized or "trend" in normalized):
        return "compare_over_time"
    if "cause" in normalized or "causing" in normalized or "why" in normalized:
        return "cause_analysis"
    if "affected by" in normalized or "affect" in normalized or "impact" in normalized:
        return "impact_traversal"
    return "impact_traversal"


def _extract_focus_entity(question: str) -> str | None:
    """Extract a single focus entity from common impact/cause phrasing."""
    quoted = re.findall(r'"([^"]+)"', question)
    if quoted:
        return quoted[0].strip()

    patterns = [
        r"affected by\s+(.+)$",
        r"affects?\s+(.+)$",
        r"causing\s+(.+)$",
        r"cause of\s+(.+)$",
        r"behavior\s+(.+)$",
    ]
    lowered = question.lower()
    for pattern in patterns:
        match = re.search(pattern, lowered)
        if match:
            return match.group(1).strip(" ?.")
    return None


def _extract_compare_entities(question: str) -> tuple[str | None, str | None]:
    """Extract A/B entities from compare phrasing."""
    quoted = re.findall(r'"([^"]+)"', question)
    if len(quoted) >= 2:
        return quoted[0].strip(), quoted[1].strip()

    match = re.search(r"compare\s+(.+?)\s+to\s+(.+?)(?:\s+over time|\?|$)", question, re.I)
    if not match:
        return None, None
    return match.group(1).strip(" .?"), match.group(2).strip(" .?")


def _search_entities(entity_query: str, size: int = 5) -> list[dict[str, Any]]:
    """Search the entities index and return canonical graph nodes."""
    client = _get_opensearch_client()
    entities_index = _resolve_graph_index_name("ENTITY_INDEX_NAME", "entities")
    body = {
        "size": size,
        "query": {
            "bool": {
                "should": [
                    {"term": {"name.keyword": entity_query}},
                    {"term": {"aliases": entity_query}},
                    {
                        "multi_match": {
                            "query": entity_query,
                            "fields": ["name^3", "description", "aliases"],
                        }
                    },
                ],
                "minimum_should_match": 1,
            }
        },
    }
    response = client.search(index=entities_index, body=body)
    hits = response.get("hits", {}).get("hits", [])
    return [hit.get("_source", {}) for hit in hits]


def _expand_outgoing_edges(
    seed_entity_ids: list[str], max_hops: int, max_neighbors: int
) -> list[dict[str, Any]]:
    """Traverse outgoing edges with bounded BFS."""
    client = _get_opensearch_client()
    edges_index = _resolve_graph_index_name("EDGE_INDEX_NAME", "edges")
    frontier = list(seed_entity_ids)
    visited = set(seed_entity_ids)
    collected_edges: list[dict[str, Any]] = []

    for depth in range(1, max_hops + 1):
        if not frontier:
            break
        query = {
            "size": max(max_neighbors * len(frontier), max_neighbors),
            "query": {"bool": {"filter": [{"terms": {"src_id": frontier}}]}},
            "sort": [{"relation_weight": {"order": "desc"}}, {"timestamp": {"order": "desc"}}],
        }
        response = client.search(index=edges_index, body=query)
        hits = response.get("hits", {}).get("hits", [])
        next_frontier: list[str] = []
        for hit in hits[:max_neighbors]:
            edge = hit.get("_source", {})
            edge["depth"] = depth
            collected_edges.append(edge)
            dst_id = edge.get("dst_id")
            if dst_id and dst_id not in visited:
                visited.add(dst_id)
                next_frontier.append(dst_id)
        frontier = next_frontier
    return collected_edges


def _build_monthly_timeline(entity_id: str, lookback_days: int) -> list[dict[str, Any]]:
    """Build monthly edge activity timeline for an entity."""
    client = _get_opensearch_client()
    edges_index = _resolve_graph_index_name("EDGE_INDEX_NAME", "edges")
    start_date = (datetime.now(timezone.utc) - timedelta(days=lookback_days)).strftime(
        "%Y-%m-%d"
    )
    body = {
        "size": 0,
        "query": {
            "bool": {
                "filter": [
                    {
                        "bool": {
                            "should": [
                                {"term": {"src_id": entity_id}},
                                {"term": {"dst_id": entity_id}},
                            ],
                            "minimum_should_match": 1,
                        }
                    },
                    {"range": {"timestamp": {"gte": start_date}}},
                ]
            }
        },
        "aggs": {
            "by_month": {
                "date_histogram": {
                    "field": "timestamp",
                    "calendar_interval": "month",
                    "min_doc_count": 0,
                }
            }
        },
    }
    response = client.search(index=edges_index, body=body)
    buckets = response.get("aggregations", {}).get("by_month", {}).get("buckets", [])
    return [
        {"month": b.get("key_as_string"), "edge_count": b.get("doc_count", 0)}
        for b in buckets
    ]


def graph_rag_retrieve(
    question: str, max_hops: int = 2, max_neighbors: int = 8, lookback_days: int = 365
) -> dict[str, Any]:
    """Retrieve graph evidence for relational questions.

    Use this tool for relational queries like:
    - "What else is affected by X"
    - "Compare A to B over time"
    - "What is causing behavior X"
    """
    try:
        intent = _classify_graph_intent(question)
        seeds: list[dict[str, Any]] = []

        if intent == "compare_over_time":
            entity_a, entity_b = _extract_compare_entities(question)
            if entity_a:
                seeds.extend(_search_entities(entity_a, size=1))
            if entity_b:
                seeds.extend(_search_entities(entity_b, size=1))
            if not seeds:
                seeds = _search_entities(question, size=2)
        else:
            focus = _extract_focus_entity(question)
            if focus:
                seeds = _search_entities(focus, size=3)
            if not seeds:
                seeds = _search_entities(question, size=3)

        if not seeds:
            return {
                "status": "success",
                "intent": intent,
                "seed_entities": [],
                "graph_context_text": "No graph entities matched the query.",
            }

        seed_ids = [seed.get("entity_id") for seed in seeds if seed.get("entity_id")]
        if not seed_ids:
            return {
                "status": "success",
                "intent": intent,
                "seed_entities": seeds,
                "graph_context_text": "Seed entities were found but missing entity_id fields.",
            }

        if intent == "compare_over_time":
            timelines = []
            for seed in seeds:
                entity_id = seed.get("entity_id")
                if not entity_id:
                    continue
                timelines.append(
                    {
                        "entity_id": entity_id,
                        "entity_name": seed.get("name"),
                        "timeline": _build_monthly_timeline(entity_id, lookback_days),
                    }
                )
            context_lines = [
                f"{item['entity_name']} ({item['entity_id']}): {len(item['timeline'])} time buckets"
                for item in timelines
            ]
            return {
                "status": "success",
                "intent": intent,
                "seed_entities": seeds,
                "timelines": timelines,
                "graph_context_text": " | ".join(context_lines),
            }

        if intent == "cause_analysis":
            client = _get_opensearch_client()
            edges_index = _resolve_graph_index_name("EDGE_INDEX_NAME", "edges")
            start_date = (datetime.now(timezone.utc) - timedelta(days=lookback_days)).strftime(
                "%Y-%m-%d"
            )
            body = {
                "size": max_neighbors * max_hops,
                "query": {
                    "bool": {
                        "filter": [
                            {"terms": {"dst_id": seed_ids}},
                            {"range": {"timestamp": {"gte": start_date}}},
                        ]
                    }
                },
                "sort": [
                    {"relation_weight": {"order": "desc"}},
                    {"timestamp": {"order": "desc"}},
                ],
            }
            response = client.search(index=edges_index, body=body)
            edges = [hit.get("_source", {}) for hit in response.get("hits", {}).get("hits", [])]
            return {
                "status": "success",
                "intent": intent,
                "seed_entities": seeds,
                "candidate_causes": edges,
                "graph_context_text": f"Retrieved {len(edges)} incoming candidate-cause edges.",
            }

        edges = _expand_outgoing_edges(seed_ids, max_hops=max_hops, max_neighbors=max_neighbors)
        affected_nodes = sorted({edge.get("dst_name") for edge in edges if edge.get("dst_name")})
        return {
            "status": "success",
            "intent": intent,
            "seed_entities": seeds,
            "paths": edges,
            "affected_entities": affected_nodes,
            "graph_context_text": (
                f"Retrieved {len(edges)} edges across up to {max_hops} hops. "
                f"Affected entities: {', '.join(affected_nodes[:10])}"
            ),
        }
    except Exception as e:
        return {
            "status": "error",
            "error_message": str(e),
            "intent": "unknown",
            "seed_entities": [],
        }


def search_podcast_transcripts(query: str, k: int = 6) -> dict[str, Any]:
    """Search podcast transcripts in OpenSearch using semantic similarity.

    Use this tool when the user asks questions about podcast content, episodes,
    topics discussed, or advice given in the transcripts.

    Args:
        query: The search query (e.g., "how do I create healthy boundaries?").
        k: Number of results to return (default 6).

    Returns:
        dict: Contains "documents" (formatted for LLM) and "episodes" (unique episodes with metadata).
    """
    try:
        vector_search = _get_vector_search()
        results = vector_search.similarity_search_with_score(
            query,
            vector_field="content_vector",
            text_field="content",
            metadata_field="*",
            k=k,
        )
    except Exception as e:
        return {"status": "error", "error_message": str(e), "documents": [], "episodes": []}

    if not results:
        return {"status": "success", "documents": [], "episodes": []}

    formatted_docs = []
    episodes_dict = {}
    for result in results:
        doc = result[0] if isinstance(result, tuple) else result
        title = doc.metadata.get("title", "Unknown")
        url = _construct_episode_url(doc.metadata)
        content = doc.page_content
        formatted_docs.append(f"Title: {title}\nURL: {url}\nContent: {content}")

        base_url = _get_base_episode_url(doc.metadata)
        episode_key = f"{title} - {base_url}"
        if episode_key not in episodes_dict:
            episodes_dict[episode_key] = {
                "title": title,
                "url": base_url,
                "description": doc.metadata.get("description", ""),
            }

    return {
        "status": "success",
        "documents": formatted_docs,
        "documents_text": "\n\n".join(formatted_docs),
        "episodes": list(episodes_dict.values()),
    }


root_agent = Agent(
    name="podcast_agent",
    model="gemini-2.0-flash",
    description=(
        "Agent that answers podcast questions using OpenSearch semantic retrieval "
        "and graph-style relational retrieval."
    ),
    instruction="""You are a helpful assistant answering questions about a podcast.

Use tools with this strategy:
1. For relational questions (affected by, compare over time, causes), call 'graph_rag_retrieve' first.
2. For content quotes and supporting passages, call 'search_podcast_transcripts'.
3. Synthesize a concise answer that includes:
   - direct quotes from retrieved transcript documents,
   - relational findings from graph retrieval (if used),
   - source citations as markdown links: [Episode Title](URL).
4. If no relevant results are found, say "I don't have any information on that."
5. Do not invent quotes or sources.
6. Keep responses concise but informative (around 800 characters).

For greetings or clearly off-topic requests, respond naturally without tools.""",
    tools=[graph_rag_retrieve, search_podcast_transcripts],
)

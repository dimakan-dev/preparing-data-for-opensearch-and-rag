"""Configuration helpers for the lightweight agent layer."""

from __future__ import annotations

import os

SUPPORTED_MODES = [
    "auto",
    "ask",
    "ask_full_episode",
    "research",
    "enhanced_research",
    "find_clips",
    "find_clips_multi_episode",
    "compare",
    "versus",
    "versus (multi-episode)",
    "learning_path",
]
INTERNAL_TASKS = [
    "qa",
    "research",
    "research_enhanced",
    "clips",
    "clips_episodes",
    "compare",
    "compare_vs",
    "compare_vs_multi",
    "learning_path",
    "full_episode",
]
RETRIEVAL_STRATEGIES = [
    "keyword",
    "semantic",
    "hybrid",
    "hybrid_clips_episodes",
    "metadata_filtered_hybrid",
    "metadata_filtered_hybrid_clips_episodes",
    "full_episode",
    "research_enhanced",
]


def resolve_chunk_index_name() -> str:
    """Resolve the transcript chunk index name with timestamp default."""
    base_index_name = os.getenv("INDEX_NAME")
    explicit = os.getenv("INDEX_NAME_WITH_TIMESTAMPS")
    if explicit:
        return explicit
    if not base_index_name:
        raise ValueError("INDEX_NAME or INDEX_NAME_WITH_TIMESTAMPS must be set in .env")
    return f"{base_index_name}_timestamps"


def resolve_opensearch_url() -> str:
    """Return OpenSearch service URL or raise a clear error."""
    opensearch_url = os.getenv("OPENSEARCH_SERVICE_URI")
    if not opensearch_url:
        raise ValueError("OPENSEARCH_SERVICE_URI must be set in .env")
    return opensearch_url

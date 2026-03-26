"""Typed models for the lightweight agent layer."""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class AgentHit:
    """Single transcript hit returned by retrieval."""

    chunk_id: str
    episode_id: str
    episode_title: str
    speaker: str | None
    timestamp_start: int | None
    timestamp_end: int | None
    text: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentEvidence:
    """Evidence item shown to users and used for synthesis."""

    episode_id: str
    episode_title: str
    quote: str
    speaker: str | None
    timestamp_start: int | None
    timestamp_end: int | None
    chunk_id: str
    score: float
    # compare_vs: "keyword_a" | "keyword_b" | "semantic"
    source_leg: str | None = None


@dataclass
class ClipResult:
    """Candidate clip segment for clip-finding mode."""

    episode_id: str
    episode_title: str
    timestamp_start: int | None
    timestamp_end: int | None
    excerpt: str
    reason: str
    speaker: str | None = None


@dataclass
class ComparisonResult:
    """Structured comparison output."""

    target_a: str
    target_b: str
    similarities: list[str]
    differences: list[str]
    evidence_by_target: dict[str, list[AgentEvidence]]
    semantic_evidence: list[AgentEvidence] = field(default_factory=list)


@dataclass
class LearningPathItem:
    """Ordered item for learning-path mode."""

    order: int
    episode_id: str
    episode_title: str
    timestamp_start: int | None
    timestamp_end: int | None
    reason: str


@dataclass
class AgentResponse:
    """Top-level response from AgentService."""

    mode: str
    retrieval_strategy: str
    summary: str
    evidence: list[AgentEvidence]
    structured_data: dict[str, Any] = field(default_factory=dict)
    debug_info: dict[str, Any] = field(default_factory=dict)
    # Provider label (e.g. OpenAI) and resolved model id for UI / logging
    llm_provider: str | None = None
    llm_model: str | None = None

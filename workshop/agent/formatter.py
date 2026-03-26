"""Formatting helpers for mode-specific agent outputs."""

from __future__ import annotations

import os
from collections import defaultdict

from agent.types import AgentEvidence, AgentHit, ClipResult, ComparisonResult, LearningPathItem


def full_episode_transcript_block(hits: list[AgentHit], max_chars: int | None = None) -> str:
    """Concatenate chunk texts in retrieval order for LLM grounding (full-episode mode)."""
    cap = max_chars
    if cap is None:
        raw = os.getenv("FULL_EPISODE_MAX_CHARS", "").strip()
        cap = int(raw) if raw.isdigit() else 120_000
    parts: list[str] = []
    total = 0
    truncated = False
    for hit in hits:
        ts = hit.timestamp_start
        head = f"[ts={ts}s] " if ts is not None else ""
        line = f"{head}{hit.text}"
        if total + len(line) + 1 > cap:
            remain = cap - total - 1
            if remain > 0:
                parts.append(line[:remain])
            truncated = True
            break
        parts.append(line)
        total += len(line) + 1
    body = "\n\n".join(parts)
    if truncated:
        body += "\n\n[TRANSCRIPT TRUNCATED: raise FULL_EPISODE_MAX_CHARS if needed]"
    return body


def hits_to_evidence(
    hits: list[AgentHit], max_items: int = 8, quote_max: int = 450
) -> list[AgentEvidence]:
    """Convert retrieval hits into concise evidence objects."""
    evidence: list[AgentEvidence] = []
    for hit in hits[:max_items]:
        leg = None
        if hit.metadata:
            leg = hit.metadata.get("compare_vs_leg")
        evidence.append(
            AgentEvidence(
                episode_id=hit.episode_id,
                episode_title=hit.episode_title,
                quote=hit.text[:quote_max],
                speaker=hit.speaker,
                timestamp_start=hit.timestamp_start,
                timestamp_end=hit.timestamp_end,
                chunk_id=hit.chunk_id,
                score=hit.score,
                source_leg=leg,
            )
        )
    return evidence


def format_clips(hits: list[AgentHit], max_items: int = 6) -> list[ClipResult]:
    """Build clip candidates from top reranked hits."""
    clips: list[ClipResult] = []
    for hit in hits[:max_items]:
        if hit.timestamp_start is None:
            reason = "Relevant content, but timestamp precision is limited in source metadata."
        else:
            reason = "High relevance with explicit timestamp anchor for clipping."
        clips.append(
            ClipResult(
                episode_id=hit.episode_id,
                episode_title=hit.episode_title,
                timestamp_start=hit.timestamp_start,
                timestamp_end=hit.timestamp_end,
                excerpt=hit.text[:280],
                reason=reason,
                speaker=hit.speaker,
            )
        )
    return clips


def format_research_grouping(evidence: list[AgentEvidence]) -> dict[str, list[AgentEvidence]]:
    """Group evidence by episode title for research mode."""
    grouped: dict[str, list[AgentEvidence]] = defaultdict(list)
    for item in evidence:
        grouped[item.episode_title].append(item)
    return dict(grouped)


def format_comparison(query: str, evidence: list[AgentEvidence]) -> ComparisonResult:
    """Create a basic comparison structure using top observed targets."""
    lower_query = query.lower()
    target_a = "Target A"
    target_b = "Target B"
    if " vs " in lower_query:
        parts = query.split(" vs ", 1)
        target_a, target_b = parts[0].strip(), parts[1].strip()
    elif " versus " in lower_query:
        parts = query.split(" versus ", 1)
        target_a, target_b = parts[0].strip(), parts[1].strip()

    by_target = {
        target_a: evidence[::2],
        target_b: evidence[1::2],
    }
    similarities = [
        "Both sides discuss related themes in practical contexts.",
        "Both include actionable advice rather than purely abstract discussion.",
    ]
    differences = [
        "One side emphasizes tactical implementation; the other is more reflective.",
        "Evidence density varies across sides, so confidence is uneven.",
    ]
    return ComparisonResult(
        target_a=target_a,
        target_b=target_b,
        similarities=similarities,
        differences=differences,
        evidence_by_target=by_target,
        semantic_evidence=[],
    )


def format_comparison_vs(
    entity_a: str,
    entity_b: str,
    evidence: list[AgentEvidence],
) -> ComparisonResult:
    """Split Versus-mode evidence by retrieval leg (keyword A / keyword B / semantic)."""
    key_a: list[AgentEvidence] = []
    key_b: list[AgentEvidence] = []
    sem: list[AgentEvidence] = []
    for item in evidence:
        if item.source_leg == "keyword_a":
            key_a.append(item)
        elif item.source_leg == "keyword_b":
            key_b.append(item)
        elif item.source_leg == "semantic":
            sem.append(item)
    similarities = [
        "Use keyword passages for each named subject plus semantic hits on the full question.",
        "When one side has sparse keyword hits, treat coverage as uneven and say so.",
    ]
    differences = [
        f"Keyword retrieval for “{entity_a}” may surface different episodes than for “{entity_b}”.",
        "Semantic matches reflect the overall comparison question, not each keyword in isolation.",
    ]
    return ComparisonResult(
        target_a=entity_a,
        target_b=entity_b,
        similarities=similarities,
        differences=differences,
        evidence_by_target={entity_a: key_a, entity_b: key_b},
        semantic_evidence=sem,
    )


def format_learning_path(hits: list[AgentHit], max_items: int = 6) -> list[LearningPathItem]:
    """Create a simple beginner-to-advanced sequence."""
    path_items: list[LearningPathItem] = []
    ranked = sorted(hits, key=lambda item: item.score, reverse=True)[:max_items]
    ranked = sorted(ranked, key=lambda item: (item.timestamp_start is None, item.timestamp_start or 0))
    for idx, hit in enumerate(ranked, start=1):
        if idx <= 2:
            reason = "Foundational context to start with."
        elif idx <= 4:
            reason = "Builds on fundamentals with concrete examples."
        else:
            reason = "Advanced perspective to deepen understanding."
        path_items.append(
            LearningPathItem(
                order=idx,
                episode_id=hit.episode_id,
                episode_title=hit.episode_title,
                timestamp_start=hit.timestamp_start,
                timestamp_end=hit.timestamp_end,
                reason=reason,
            )
        )
    return path_items


def evidence_to_prompt_block(evidence: list[AgentEvidence]) -> str:
    """Render evidence list as compact prompt input."""
    lines: list[str] = []
    for item in evidence:
        lines.append(
            (
                f"Episode: {item.episode_title} | "
                f"Timestamp: {item.timestamp_start} - {item.timestamp_end} | "
                f"Speaker: {item.speaker or 'N/A'} | "
                f"Quote: {item.quote}"
            )
        )
    return "\n".join(lines)


def evidence_to_compare_vs_prompt_block(
    entity_a: str,
    entity_b: str,
    evidence: list[AgentEvidence],
) -> str:
    """Three-section prompt block for Versus mode (keyword A, keyword B, semantic)."""
    key_a = [e for e in evidence if e.source_leg == "keyword_a"]
    key_b = [e for e in evidence if e.source_leg == "keyword_b"]
    sem = [e for e in evidence if e.source_leg == "semantic"]
    sections = [
        f"### Keyword evidence (multi_match) for: {entity_a}",
        evidence_to_prompt_block(key_a) if key_a else "(no passages)",
        f"### Keyword evidence (multi_match) for: {entity_b}",
        evidence_to_prompt_block(key_b) if key_b else "(no passages)",
        "### Semantic evidence (vector similarity on the full comparison question)",
        evidence_to_prompt_block(sem) if sem else "(no passages)",
    ]
    return "\n".join(sections)

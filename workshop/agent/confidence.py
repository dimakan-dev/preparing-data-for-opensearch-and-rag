"""Heuristic retrieval confidence from evidence scores and pipeline metadata.

Scores are not calibrated probabilities — they reflect relative retrieval strength
and coverage within this response only.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any

from agent.types import AgentEvidence


@dataclass
class ConfidenceBreakdown:
    """Explainable confidence for the current query response."""

    level: str  # "high" | "medium" | "low"
    score_0_1: float
    summary: str
    rationale_lines: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def compute_retrieval_confidence(
    evidence: list[AgentEvidence],
    debug_info: dict[str, Any],
    *,
    mode: str,
) -> ConfidenceBreakdown:
    """Combine evidence strength, margin, coverage, and mode-specific signals."""
    rationale: list[str] = []
    details: dict[str, Any] = {}

    raw_hit_count = int(debug_info.get("raw_hit_count") or 0)
    reranked = int(debug_info.get("reranked_hit_count") or 0)
    synthesis_route = str(debug_info.get("synthesis_route") or "")

    details["raw_hit_count"] = raw_hit_count
    details["reranked_hit_count"] = reranked
    details["synthesis_route"] = synthesis_route

    if not evidence:
        return ConfidenceBreakdown(
            level="low",
            score_0_1=0.15,
            summary="Low — no evidence retrieved",
            rationale_lines=[
                "No transcript chunks were returned for this query.",
                "Treat the answer as unsupported unless it explicitly says no data was found.",
            ],
            details=details,
        )

    scores = sorted([float(e.score) for e in evidence], reverse=True)
    s_max = scores[0]
    s_mean_top3 = sum(scores[: min(3, len(scores))]) / min(3, len(scores))
    k5 = min(5, len(scores))
    s_kth = scores[k5 - 1] if k5 else 0.0
    margin = s_max - s_kth

    details["max_score"] = round(s_max, 4)
    details["mean_top3_score"] = round(s_mean_top3, 4)
    details["score_margin_top_vs_kth"] = round(margin, 4)
    details["distinct_episodes"] = len({e.episode_id for e in evidence})

    # Relative strength (hybrid scores can exceed 1.0)
    strength = _clamp01(s_max / (s_max + 3.0))
    rationale.append(f"Top chunk score {s_max:.3f} (relative strength {strength:.2f}).")

    # Ambiguity: flat score distribution → less distinct best passage
    denom = max(s_max, 1e-6)
    margin_ratio = margin / denom
    details["margin_ratio"] = round(margin_ratio, 4)
    if margin_ratio < 0.08 and len(scores) >= 3:
        ambiguity = 0.65
        rationale.append("Scores are close together — retrieval may be ambiguous.")
    else:
        ambiguity = 1.0

    # Coverage from pipeline
    cov = _clamp01(raw_hit_count / 12.0)
    rationale.append(f"Initial hits: {raw_hit_count}; after rerank: {reranked}.")

    # Episode diversity
    n_ep = details["distinct_episodes"]
    diversity = _clamp01(n_ep / 5.0)
    if n_ep >= 2:
        rationale.append(f"Evidence spans {n_ep} episode(s).")

    # Weighted blend (retrieval-centric)
    blended = (
        0.38 * strength
        + 0.12 * ambiguity
        + 0.20 * cov
        + 0.20 * diversity
        + 0.10 * _clamp01(s_mean_top3 / (s_mean_top3 + 3.0))
    )

    # Versus modes: penalize imbalanced keyword vs semantic legs
    if mode in ("compare_vs", "compare_vs_multi"):
        legs = [e.source_leg for e in evidence if e.source_leg]
        leg_counts = Counter(legs)
        details["evidence_by_leg"] = dict(leg_counts)
        if len(leg_counts) >= 2:
            hi = max(leg_counts.values())
            lo = min(leg_counts.values())
            if hi > 0:
                balance = lo / hi
                details["leg_balance_ratio"] = round(balance, 4)
                if balance < 0.35:
                    blended *= 0.82
                    rationale.append(
                        "Retrieval is uneven across versus legs — comparisons may be one-sided."
                    )

    if synthesis_route == "deterministic_fallback":
        blended *= 0.88
        rationale.append(
            "Synthesis used a template fallback (chat model unavailable or empty output)."
        )

    score_1 = _clamp01(blended)

    if score_1 >= 0.62:
        level = "high"
        summary = f"High — retrieval confidence {score_1:.2f} (heuristic, not a probability)"
    elif score_1 >= 0.38:
        level = "medium"
        summary = f"Medium — retrieval confidence {score_1:.2f} (heuristic, not a probability)"
    else:
        level = "low"
        summary = f"Low — retrieval confidence {score_1:.2f} (heuristic, not a probability)"

    rationale.append(
        "This score summarizes chunk strength, hit coverage, and episode spread — not answer correctness."
    )

    return ConfidenceBreakdown(
        level=level,
        score_0_1=round(score_1, 4),
        summary=summary,
        rationale_lines=rationale,
        details=details,
    )

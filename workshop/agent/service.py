"""Thin orchestration service for agent-style query handling."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from typing import Any

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

try:
    from langchain_ollama import ChatOllama

    OLLAMA_AVAILABLE = True
except ImportError:
    OLLAMA_AVAILABLE = False

try:
    from langchain_google_genai import ChatGoogleGenerativeAI

    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False

from agent.formatter import (
    evidence_to_compare_vs_prompt_block,
    evidence_to_prompt_block,
    format_clips,
    format_comparison,
    format_comparison_vs,
    format_learning_path,
    format_research_grouping,
    full_episode_transcript_block,
    hits_to_evidence,
)
from agent.planner import (
    choose_retrieval_strategy,
    classify_query_mode,
    extract_compare_entities,
    extract_filters,
    resolve_mode,
)
from agent.prompts import (
    COMPARE_PROMPT,
    COMPARE_VS_PROMPT,
    ENHANCED_RESEARCH_PROMPT,
    FULL_EPISODE_QA_PROMPT,
    INTENT_CLASSIFICATION_PROMPT,
    LEARNING_PATH_PROMPT,
    QA_PROMPT,
    RESEARCH_PROMPT,
    SYSTEM_GROUNDING_RULES,
)
from agent.tools import (
    dedupe_and_rerank_hits,
    expand_hit_context,
    lookup_episode_metadata,
    search_full_episode,
    search_transcripts,
)
from agent.tools.transcript_search import search_compare_vs_triple, search_compare_vs_triple_multi_episode
from agent.confidence import compute_retrieval_confidence
from agent.types import AgentHit, AgentResponse

_VALID_AUTO_INTENTS = frozenset({"qa", "research", "clips", "compare", "learning_path"})


def _dominant_episode_title_from_hits(hits: list[AgentHit]) -> str | None:
    """Pick the episode with strongest aggregate retrieval scores (tie-break: more chunks)."""
    if not hits:
        return None
    from collections import defaultdict

    score_sum: dict[str, float] = defaultdict(float)
    chunk_count: dict[str, int] = defaultdict(int)
    id_to_title: dict[str, str] = {}
    for h in hits:
        eid = h.episode_id
        score_sum[eid] += float(h.score)
        chunk_count[eid] += 1
        id_to_title[eid] = h.episode_title
    best_id = max(
        score_sum.keys(),
        key=lambda eid: (score_sum[eid], chunk_count[eid]),
    )
    return id_to_title.get(best_id)


def _parse_intent_label(raw: str) -> str | None:
    """Parse LLM output into a valid auto-intent label, or None."""
    text = (raw or "").strip()
    if not text:
        return None
    first = text.splitlines()[0].strip()
    if first.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 2 and lines[-1].strip().startswith("```"):
            inner = "\n".join(lines[1:-1])
        else:
            inner = "\n".join(lines[1:])
        if inner.strip():
            first = inner.strip().splitlines()[0]
    if first.startswith("{") and "intent" in first:
        try:
            obj = json.loads(first)
            v = obj.get("intent")
            if isinstance(v, str) and v.strip().lower() in _VALID_AUTO_INTENTS:
                return v.strip().lower()
        except json.JSONDecodeError:
            pass
    for word in first.replace(":", " ").replace(",", " ").split():
        w = word.strip().lower().strip("'\"`")
        if w in _VALID_AUTO_INTENTS:
            return w
    return None


def _emit_step(
    on_step: Callable[[str, dict[str, Any]], None] | None,
    phase: str,
    payload: dict[str, Any],
) -> None:
    if on_step is not None:
        on_step(phase, payload)


def _structured_output_detail(resolved_mode: str, structured_data: dict[str, Any]) -> tuple[str, str]:
    """Return (stage_title, detail_markdown) for pipeline step 8."""
    if resolved_mode in ("clips", "clips_episodes"):
        n = len(structured_data.get("clips") or [])
        cap = " plus distinct-episode keyword aggregation" if resolved_mode == "clips_episodes" else ""
        return (
            "Clip candidates",
            f"Emitted **{n}** clip candidate(s){cap} from ranked hits.",
        )
    if resolved_mode in ("compare_vs", "compare_vs_multi"):
        return (
            "Comparison (Versus) layout",
            "Structured similarities/differences plus evidence buckets per subject (and semantic leg where applicable).",
        )
    if resolved_mode == "compare":
        return (
            "Comparison layout",
            "Structured similarities/differences with evidence grouped by implied targets.",
        )
    if resolved_mode == "learning_path":
        n = len(structured_data.get("learning_path") or [])
        return (
            "Learning path ordering",
            f"Formatter emits **{n}** ordered step(s): score-ranked, then stable time order; "
            "labels foundational → intermediate → advanced by position.",
        )
    if resolved_mode == "research":
        n = len(structured_data.get("research_groups") or {})
        return (
            "Research grouping",
            f"Grouped evidence into **{n}** episode bucket(s) for thematic scanning.",
        )
    if resolved_mode == "research_enhanced":
        fe = structured_data.get("full_episode") or {}
        n = int(fe.get("chunk_count") or 0)
        return (
            "Enhanced research (full episode)",
            f"Hybrid discovery → dominant episode → **{n}** transcript chunk(s) in time order for "
            "technical synthesis.",
        )
    if resolved_mode == "full_episode":
        fe = structured_data.get("full_episode") or {}
        n = int(fe.get("chunk_count") or 0)
        return (
            "Full episode context",
            f"Single episode: **{n}** transcript chunk(s) in time order for synthesis (subject to context limits).",
        )
    return (
        "Evidence packaging",
        "Evidence list prepared for grounded QA-style summary.",
    )


def _build_pipeline_trace(
    *,
    input_mode: str,
    resolved_mode: str,
    intent_resolution_note: str | None = None,
    filters: dict[str, Any],
    retrieval_strategy: str,
    raw_hit_count: int,
    expansion_anchor_hits: int,
    expansion_chunks_added: int,
    reranked_hit_count: int,
    is_full_episode: bool,
    metadata_lookups: int,
    synthesis_route: str,
    model_type: str,
    primary_search_opensearch: dict[str, Any],
    expansion_opensearch: list[dict[str, Any]],
    metadata_opensearch: dict[str, Any],
    structured_data: dict[str, Any],
    compare_vs_fallback: dict[str, Any],
    compare_vs_multi_fallback: dict[str, Any],
) -> dict[str, Any]:
    """Human-readable pipeline trace for all agent modes (stages match the orchestration order)."""
    input_norm = (input_mode or "").lower().strip()
    if input_norm not in ("auto", ""):
        mode_source = f"UI mode `{input_mode}` → internal `{resolved_mode}`"
    else:
        auto_note = f"Auto classifier → `{resolved_mode}`"
        if intent_resolution_note:
            mode_source = f"{auto_note} — {intent_resolution_note}"
        else:
            mode_source = auto_note
    filter_note = (
        f"Applied filters: {filters}"
        if filters
        else "No speaker/title filters; full index eligible."
    )
    fallback_bits: list[str] = []
    if compare_vs_fallback.get("compare_vs_entity_extraction_failed"):
        fallback_bits.append("Versus → Compare fallback (could not parse two subjects).")
    if compare_vs_multi_fallback.get("compare_vs_multi_entity_extraction_failed"):
        fallback_bits.append("Versus (multi) → Compare fallback (could not parse two subjects).")
    fallback_suffix = f" {' '.join(fallback_bits)}" if fallback_bits else ""

    if is_full_episode:
        expansion_detail = (
            f"Full-episode mode: de-duplicated **{raw_hit_count}** raw row(s) into a single time-ordered "
            "transcript stream (no ±1 neighbor expansion)."
        )
        expansion_os: dict[str, Any] = {
            "note": "No neighbor expansion — chronological merge of episode chunks.",
        }
    elif resolved_mode == "research_enhanced":
        disc_exp = primary_search_opensearch.get("discovery_expansion_requests") or []
        expansion_detail = (
            f"Enhanced research: hybrid discovery returned **{raw_hit_count}** row(s); ±1 neighbor expansion "
            f"on anchor hit(s) (+{expansion_chunks_added} additional row(s)); then loaded the dominant episode "
            "as a full time-ordered transcript for synthesis."
        )
        expansion_os = {
            "note": "Discovery neighbor expansion, then full-episode fetch (see primary search payload).",
            "discovery_expansion_requests": disc_exp,
            "count": len(disc_exp),
        }
    else:
        expansion_detail = (
            f"For the top {expansion_anchor_hits} hit(s), fetch ±1 neighboring chunks in-episode "
            f"(+{expansion_chunks_added} additional chunk row(s) merged into the working set)."
        )
        expansion_os = {
            "expansion_requests": expansion_opensearch,
            "count": len(expansion_opensearch),
        }

    stage8_title, stage8_detail = _structured_output_detail(resolved_mode, structured_data)

    steps: list[dict[str, Any]] = [
        {
            "step": 1,
            "stage": "Intent",
            "detail": mode_source + fallback_suffix,
            "opensearch": {
                "note": "No OpenSearch call — intent classification (heuristic; optional LLM when Auto mode yields qa).",
            },
        },
        {
            "step": 2,
            "stage": "Query filters",
            "detail": filter_note,
            "opensearch": {"note": "No OpenSearch call — filters parsed from query text."},
        },
        {
            "step": 3,
            "stage": "Retrieval plan",
            "detail": f"Strategy `{retrieval_strategy}` (hybrid / semantic / keyword per planner).",
            "opensearch": {"note": "No OpenSearch call — heuristic strategy selection."},
        },
        {
            "step": 4,
            "stage": "Primary search",
            "detail": f"OpenSearch returned **{raw_hit_count}** transcript chunk row(s) for this request.",
            "opensearch": primary_search_opensearch,
        },
        {
            "step": 5,
            "stage": "Context expansion",
            "detail": expansion_detail,
            "opensearch": expansion_os,
        },
        {
            "step": 6,
            "stage": "Dedupe & rerank",
            "detail": (
                f"Merge, score-sort, and cap to **{reranked_hit_count}** segment(s) for evidence + downstream formatting."
            ),
            "opensearch": {"note": "No OpenSearch call — in-memory dedupe and rerank."},
        },
        {
            "step": 7,
            "stage": "Episode metadata",
            "detail": f"Resolve titles/URLs/art for **{metadata_lookups}** episode record(s) (catalog + lookup).",
            "opensearch": metadata_opensearch,
        },
        {
            "step": 8,
            "stage": stage8_title,
            "detail": stage8_detail,
            "opensearch": {"note": "No OpenSearch call — formatter for this mode."},
        },
        {
            "step": 9,
            "stage": "Answer synthesis",
            "detail": (
                f"{'LLM rewrites retrieved evidence into the final answer' if synthesis_route == 'llm' else 'Deterministic template summary (chat model not used or unavailable).'} "
                f"(provider: **{model_type}**)."
            ),
            "opensearch": {"note": "No OpenSearch call — LLM or template summary."},
        },
    ]
    synth = "LLM" if synthesis_route == "llm" else "fallback"
    return {
        "total_steps": len(steps),
        "summary_line": (
            f"{len(steps)}-stage pipeline: intent → search → expand → rank → metadata → "
            f"{stage8_title.lower()} → {synth} summary."
        ),
        "steps": steps,
    }


_LLM_DEFAULT_MODEL: dict[str, str] = {
    "OpenAI": "gpt-3.5-turbo",
    "Ollama": "llama3",
    "Gemini": "gemini-2.0-flash",
}


class AgentService:
    """Coordinates query classification, retrieval, expansion, and formatting."""

    def __init__(self, model_type: str, model_name: str | None = None) -> None:
        self.model_type = model_type
        self.model_name = model_name

    def _resolved_llm_model_label(self) -> str | None:
        """Model id shown in UI (explicit selection or provider default)."""
        if self.model_name and str(self.model_name).strip():
            return str(self.model_name).strip()
        return _LLM_DEFAULT_MODEL.get(self.model_type) or None

    def _make_chat_llm_intent(self) -> Any | None:
        """Low-temperature chat model for intent classification; None if unavailable."""
        if self.model_type == "OpenAI":
            return ChatOpenAI(model=self.model_name or "gpt-3.5-turbo", temperature=0)
        if self.model_type == "Ollama":
            if not OLLAMA_AVAILABLE:
                return None
            return ChatOllama(model=self.model_name or "llama3", temperature=0)
        if self.model_type == "Gemini":
            if not GEMINI_AVAILABLE:
                return None
            gemini_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
            if not gemini_key:
                return None
            return ChatGoogleGenerativeAI(
                model=self.model_name or "gemini-2.0-flash",
                api_key=gemini_key,
                temperature=0,
            )
        return None

    def _classify_intent_llm(self, query: str) -> str | None:
        """Resolve auto intent when heuristics return qa; returns None on failure."""
        llm = self._make_chat_llm_intent()
        if not llm:
            return None
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", "You are a strict intent classifier. Output only valid JSON as instructed."),
                ("user", INTENT_CLASSIFICATION_PROMPT),
            ]
        )
        chain = prompt | llm | StrOutputParser()
        try:
            raw = chain.invoke({"query": query})
            return _parse_intent_label(raw)
        except Exception:
            return None

    def run(
        self,
        query: str,
        mode: str = "auto",
        top_k: int = 8,
        *,
        on_step: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> AgentResponse:
        """Run the end-to-end lightweight agent flow.

        Optional ``on_step(phase, payload)`` is invoked at coarse pipeline boundaries for live UI
        (e.g. Streamlit ``st.status``): primary_search, expansion, rerank, metadata, structure,
        synthesis_start, synthesis_done.
        """
        heuristic_mode = classify_query_mode(query)
        resolved_mode = resolve_mode(mode, query)
        input_mode_norm = (mode or "auto").lower().strip()
        intent_source = "ui_explicit" if input_mode_norm not in ("auto", "") else "heuristic"
        intent_resolution_note: str | None = None
        if input_mode_norm in ("auto", "") and resolved_mode == "qa":
            llm_mode = self._classify_intent_llm(query)
            if llm_mode is not None:
                if llm_mode != "qa":
                    intent_resolution_note = f"heuristic `qa` → LLM `{llm_mode}`"
                    intent_source = "llm"
                resolved_mode = llm_mode

        filters = extract_filters(query)
        retrieval_strategy = choose_retrieval_strategy(query, resolved_mode, filters)

        # Topic-only keyword query when the request is clip-like (UI clips / multi-episode clips, auto clips, or Ask + "find clips…").
        clips_keyword_topic = (
            resolved_mode in ("clips", "clips_episodes")
            or classify_query_mode(query) == "clips"
        )

        discovery_evidence_snapshot: list[Any] | None = None
        research_enhanced_discovery_meta: dict[str, Any] | None = None

        compare_vs_fallback: dict[str, Any] = {}
        compare_vs_multi_fallback: dict[str, Any] = {}
        if resolved_mode == "compare_vs":
            entity_a, entity_b = extract_compare_entities(query)
            if entity_a and entity_b:
                raw_hits, primary_search_opensearch = search_compare_vs_triple(
                    query=query,
                    entity_a=entity_a,
                    entity_b=entity_b,
                    filters=filters,
                    top_k=top_k,
                )
                retrieval_strategy = "compare_vs_triple"
            else:
                compare_vs_fallback["compare_vs_entity_extraction_failed"] = True
                compare_vs_fallback["hint"] = (
                    "Could not parse two subjects (e.g. “Compare A with B” or “A vs B”). "
                    "Falling back to standard Compare retrieval."
                )
                resolved_mode = "compare"
                raw_hits, primary_search_opensearch = search_transcripts(
                    query=query,
                    retrieval_strategy=choose_retrieval_strategy(query, resolved_mode, filters),
                    filters=filters,
                    top_k=top_k,
                    task_type=resolved_mode,
                )
        elif resolved_mode == "compare_vs_multi":
            entity_a, entity_b = extract_compare_entities(query)
            if entity_a and entity_b:
                raw_hits, primary_search_opensearch = search_compare_vs_triple_multi_episode(
                    query=query,
                    entity_a=entity_a,
                    entity_b=entity_b,
                    filters=filters,
                    top_k=top_k,
                )
                retrieval_strategy = "compare_vs_triple_multi_episode"
            else:
                compare_vs_multi_fallback["compare_vs_multi_entity_extraction_failed"] = True
                compare_vs_multi_fallback["hint"] = (
                    "Could not parse two subjects (e.g. “Compare A with B” or “A vs B”). "
                    "Falling back to standard Compare retrieval."
                )
                resolved_mode = "compare"
                raw_hits, primary_search_opensearch = search_transcripts(
                    query=query,
                    retrieval_strategy=choose_retrieval_strategy(query, resolved_mode, filters),
                    filters=filters,
                    top_k=top_k,
                    task_type=resolved_mode,
                )
        elif resolved_mode == "full_episode":
            raw_hits, primary_search_opensearch = search_full_episode(
                query=query,
                filters=filters,
                top_k=top_k,
            )
            retrieval_strategy = "full_episode"
        else:
            raw_hits, primary_search_opensearch = search_transcripts(
                query=query,
                retrieval_strategy=retrieval_strategy,
                filters=filters,
                top_k=top_k,
                task_type="clips" if clips_keyword_topic else resolved_mode,
            )

        _emit_step(
            on_step,
            "primary_search",
            {
                "resolved_mode": resolved_mode,
                "retrieval_strategy": retrieval_strategy,
                "raw_hit_count": len(raw_hits),
            },
        )

        if resolved_mode == "full_episode":
            expansion_opensearch = []
            seen_chunk: set[str] = set()
            chron: list[AgentHit] = []
            for h in sorted(
                raw_hits,
                key=lambda x: (x.timestamp_start is None, x.timestamp_start or 0, x.chunk_id),
            ):
                if h.chunk_id in seen_chunk:
                    continue
                seen_chunk.add(h.chunk_id)
                chron.append(h)
            expanded_hits = list(chron)
            reranked_hits = chron
            evidence_cap = min(50, max(6, len(reranked_hits)))
            evidence = hits_to_evidence(reranked_hits, max_items=evidence_cap, quote_max=600)
        else:
            expanded_hits = list(raw_hits)
            expansion_opensearch: list[dict[str, Any]] = []
            for hit in raw_hits[: min(3, len(raw_hits))]:
                ex_hits, ex_debug = expand_hit_context(hit, before=1, after=1)
                expanded_hits.extend(ex_hits)
                expansion_opensearch.append(ex_debug)

            evidence_cap = (
                max(12, top_k * 2) if resolved_mode in ("compare_vs", "compare_vs_multi") else max(6, top_k)
            )
            reranked_hits = dedupe_and_rerank_hits(expanded_hits, max_results=evidence_cap)
            evidence = hits_to_evidence(reranked_hits, max_items=evidence_cap)

        if resolved_mode == "research_enhanced":
            discovery_evidence_snapshot = list(evidence)
            disc_raw_n = len(raw_hits)
            disc_expanded_n = len(expanded_hits)
            disc_chunks_added = max(0, disc_expanded_n - disc_raw_n)
            discovery_os = dict(primary_search_opensearch)
            discovery_expansion_opensearch = list(expansion_opensearch)
            chosen_title = (filters.get("episode_title") or "").strip()
            if not chosen_title:
                chosen_title = (_dominant_episode_title_from_hits(reranked_hits) or "").strip()
            merge_filters = dict(filters)
            if chosen_title:
                merge_filters["episode_title"] = chosen_title
            full_hits, full_ep_os = search_full_episode(
                query=query,
                filters=merge_filters,
                top_k=top_k,
            )
            retrieval_strategy = "research_enhanced"
            expansion_opensearch = []
            seen_chunk: set[str] = set()
            chron: list[AgentHit] = []
            for h in sorted(
                full_hits,
                key=lambda x: (x.timestamp_start is None, x.timestamp_start or 0, x.chunk_id),
            ):
                if h.chunk_id in seen_chunk:
                    continue
                seen_chunk.add(h.chunk_id)
                chron.append(h)
            expanded_hits = list(chron)
            reranked_hits = chron
            evidence_cap_fe = min(50, max(6, len(reranked_hits)))
            evidence = hits_to_evidence(reranked_hits, max_items=evidence_cap_fe, quote_max=600)
            raw_hits = full_hits
            resolved_title = full_ep_os.get("full_episode_title_resolved") or chosen_title
            primary_search_opensearch = {
                "strategy": "research_enhanced",
                "discovery": discovery_os,
                "discovery_expansion_requests": discovery_expansion_opensearch,
                "full_episode_fetch": full_ep_os,
                "chosen_episode_title": resolved_title,
            }
            research_enhanced_discovery_meta = {
                "discovery_raw_hits": disc_raw_n,
                "discovery_expansion_chunks_added": disc_chunks_added,
            }

        _emit_step(
            on_step,
            "expansion",
            {"expanded_hit_count": len(expanded_hits)},
        )
        _emit_step(
            on_step,
            "rerank",
            {"reranked_hit_count": len(reranked_hits)},
        )

        metadata_map, metadata_opensearch_debug = lookup_episode_metadata(
            episode_ids=list({item.episode_id for item in reranked_hits}),
            episode_titles=list({item.episode_title for item in reranked_hits}),
        )
        _emit_step(on_step, "metadata", {"metadata_lookups": len(metadata_map)})

        structured_data: dict[str, Any] = {}
        episode_catalog: dict[str, dict[str, Any]] = {}
        for hit in reranked_hits:
            metadata = hit.metadata or {}
            image_url = (
                metadata.get("image_url")
                or metadata.get("img_url")
                or metadata.get("image")
                or metadata.get("episode_image")
            )
            youtube_url = metadata.get("youtube_url")
            fallback_url = metadata.get("url") or hit.episode_id
            episode_catalog[hit.episode_id] = {
                "title": hit.episode_title,
                "youtube_url": youtube_url,
                "url": fallback_url,
                "image_url": image_url,
            }

        for episode_id, metadata in metadata_map.items():
            if episode_id not in episode_catalog:
                episode_catalog[episode_id] = {
                    "title": metadata.get("title", "Unknown"),
                    "youtube_url": metadata.get("youtube_url"),
                    "url": metadata.get("url") or episode_id,
                    "image_url": metadata.get("image_url") or metadata.get("img_url"),
                }
            else:
                episode_catalog[episode_id]["youtube_url"] = (
                    episode_catalog[episode_id].get("youtube_url")
                    or metadata.get("youtube_url")
                )
                episode_catalog[episode_id]["image_url"] = (
                    episode_catalog[episode_id].get("image_url")
                    or metadata.get("image_url")
                    or metadata.get("img_url")
                )
                episode_catalog[episode_id]["url"] = (
                    episode_catalog[episode_id].get("url")
                    or metadata.get("url")
                    or episode_id
                )

        structured_data["episode_catalog"] = episode_catalog
        if resolved_mode in ("clips", "clips_episodes"):
            structured_data["clips"] = [clip.__dict__ for clip in format_clips(reranked_hits)]
            if resolved_mode == "clips_episodes":
                structured_data["distinct_episodes_keyword_agg"] = primary_search_opensearch.get(
                    "distinct_episodes_keyword_agg", []
                )
        elif resolved_mode in ("compare_vs", "compare_vs_multi"):
            entity_a, entity_b = extract_compare_entities(query)
            comparison = format_comparison_vs(entity_a or "A", entity_b or "B", evidence)
            structured_data["comparison"] = {
                "target_a": comparison.target_a,
                "target_b": comparison.target_b,
                "similarities": comparison.similarities,
                "differences": comparison.differences,
                "evidence_by_target": {
                    key: [item.__dict__ for item in value]
                    for key, value in comparison.evidence_by_target.items()
                },
                "semantic_evidence": [item.__dict__ for item in comparison.semantic_evidence],
            }
        elif resolved_mode == "compare":
            comparison = format_comparison(query, evidence)
            structured_data["comparison"] = {
                "target_a": comparison.target_a,
                "target_b": comparison.target_b,
                "similarities": comparison.similarities,
                "differences": comparison.differences,
                "evidence_by_target": {
                    key: [item.__dict__ for item in value]
                    for key, value in comparison.evidence_by_target.items()
                },
            }
        elif resolved_mode == "learning_path":
            structured_data["learning_path"] = [
                item.__dict__ for item in format_learning_path(reranked_hits)
            ]
        elif resolved_mode == "research":
            grouped = format_research_grouping(evidence)
            structured_data["research_groups"] = {
                key: [item.__dict__ for item in value] for key, value in grouped.items()
            }
        elif resolved_mode == "research_enhanced":
            snap = discovery_evidence_snapshot or []
            grouped = format_research_grouping(snap)
            structured_data["research_groups"] = {
                key: [item.__dict__ for item in value] for key, value in grouped.items()
            }
            structured_data["full_episode"] = {
                "episode_title": reranked_hits[0].episode_title if reranked_hits else None,
                "chunk_count": len(reranked_hits),
                "resolved_title": primary_search_opensearch.get("chosen_episode_title"),
            }
            structured_data["enhanced_research"] = {
                "note": (
                    "Hybrid retrieval picks a dominant episode (or `episode:` / `title:` filter); "
                    "the answer is synthesized from that episode’s full transcript."
                ),
                "discovery": research_enhanced_discovery_meta or {},
            }
        elif resolved_mode == "full_episode":
            structured_data["full_episode"] = {
                "episode_title": reranked_hits[0].episode_title if reranked_hits else None,
                "chunk_count": len(reranked_hits),
                "resolved_title": primary_search_opensearch.get("full_episode_title_resolved"),
            }

        _emit_step(on_step, "structure", {"resolved_mode": resolved_mode})

        _emit_step(on_step, "synthesis_start", {})
        synth_raw = self._synthesize_summary(
            resolved_mode,
            query,
            evidence,
            entity_pair=(
                extract_compare_entities(query)
                if resolved_mode in ("compare_vs", "compare_vs_multi")
                else None
            ),
            full_episode_hits=reranked_hits
            if resolved_mode in ("full_episode", "research_enhanced")
            else None,
        )
        summary = synth_raw or self._deterministic_fallback_summary(resolved_mode, evidence)
        synthesis_route = "llm" if synth_raw else "deterministic_fallback"
        _emit_step(on_step, "synthesis_done", {"synthesis_route": synthesis_route})

        if resolved_mode == "full_episode":
            anchor_hits = 0
        elif resolved_mode == "research_enhanced" and research_enhanced_discovery_meta:
            anchor_hits = min(3, int(research_enhanced_discovery_meta.get("discovery_raw_hits") or 0))
        else:
            anchor_hits = min(3, len(raw_hits))

        if resolved_mode == "research_enhanced" and research_enhanced_discovery_meta:
            chunks_added_by_expansion = int(
                research_enhanced_discovery_meta.get("discovery_expansion_chunks_added") or 0
            )
            pipeline_raw_hit_count = int(research_enhanced_discovery_meta.get("discovery_raw_hits") or 0)
        else:
            chunks_added_by_expansion = max(0, len(expanded_hits) - len(raw_hits))
            pipeline_raw_hit_count = len(raw_hits)

        pipeline_trace = _build_pipeline_trace(
            input_mode=mode,
            resolved_mode=resolved_mode,
            intent_resolution_note=intent_resolution_note,
            filters=filters,
            retrieval_strategy=retrieval_strategy,
            raw_hit_count=pipeline_raw_hit_count,
            expansion_anchor_hits=anchor_hits,
            expansion_chunks_added=chunks_added_by_expansion,
            reranked_hit_count=len(reranked_hits),
            is_full_episode=(resolved_mode == "full_episode"),
            metadata_lookups=len(metadata_map),
            synthesis_route=synthesis_route,
            model_type=self.model_type,
            primary_search_opensearch=primary_search_opensearch,
            expansion_opensearch=expansion_opensearch,
            metadata_opensearch=metadata_opensearch_debug,
            structured_data=structured_data,
            compare_vs_fallback=compare_vs_fallback,
            compare_vs_multi_fallback=compare_vs_multi_fallback,
        )

        debug_info: dict[str, Any] = {
            "resolved_mode": resolved_mode,
            "input_mode": mode,
            "intent_resolution": {
                "heuristic": heuristic_mode,
                "source": intent_source,
            },
            "filters": filters,
            "raw_hit_count": len(raw_hits),
            "expanded_hit_count": len(expanded_hits),
            "reranked_hit_count": len(reranked_hits),
            "metadata_count": len(metadata_map),
            "synthesis_route": synthesis_route,
            "opensearch_primary_search": primary_search_opensearch,
            "opensearch_expansions": expansion_opensearch,
            "opensearch_metadata_lookup": metadata_opensearch_debug,
            **compare_vs_fallback,
            **compare_vs_multi_fallback,
            "pipeline_trace": pipeline_trace,
        }
        if resolved_mode == "research_enhanced" and research_enhanced_discovery_meta:
            debug_info["research_enhanced_discovery"] = dict(research_enhanced_discovery_meta)
            debug_info["research_enhanced_full_episode_rows"] = len(raw_hits)
        if resolved_mode in ("compare_vs", "compare_vs_multi"):
            ea, eb = extract_compare_entities(query)
            debug_info["compare_vs_entities"] = {"A": ea, "B": eb}

        if resolved_mode == "learning_path":
            # Legacy shape for notebooks / JSON consumers (hop mirrors step index).
            debug_info["learning_path_workflow"] = {
                "total_hops": pipeline_trace["total_steps"],
                "summary_line": pipeline_trace["summary_line"],
                "steps": [
                    {**{k: v for k, v in s.items() if k != "step"}, "hop": s["step"]}
                    for s in pipeline_trace["steps"]
                ],
            }

        debug_info["retrieval_confidence"] = compute_retrieval_confidence(
            evidence, debug_info, mode=resolved_mode
        ).to_dict()

        return AgentResponse(
            mode=resolved_mode,
            retrieval_strategy=retrieval_strategy,
            summary=summary,
            evidence=evidence,
            structured_data=structured_data,
            debug_info=debug_info,
            llm_provider=self.model_type,
            llm_model=self._resolved_llm_model_label(),
        )

    def _synthesize_summary(
        self,
        mode: str,
        query: str,
        evidence: list[Any],
        *,
        entity_pair: tuple[str | None, str | None] | None = None,
        full_episode_hits: list[AgentHit] | None = None,
    ) -> str:
        """Use selected LLM for synthesis tasks while preserving grounding."""
        if not evidence and mode not in ("full_episode", "research_enhanced"):
            return "I could not find grounded evidence for this request."
        if mode in ("full_episode", "research_enhanced") and not full_episode_hits:
            return "I could not load transcript chunks for this episode."

        if self.model_type == "OpenAI":
            llm = ChatOpenAI(model=self.model_name or "gpt-3.5-turbo")
        elif self.model_type == "Ollama":
            if not OLLAMA_AVAILABLE:
                return ""
            llm = ChatOllama(model=self.model_name or "llama3")
        elif self.model_type == "Gemini":
            if not GEMINI_AVAILABLE:
                return ""
            gemini_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
            if not gemini_key:
                return ""
            llm = ChatGoogleGenerativeAI(
                model=self.model_name or "gemini-2.0-flash",
                api_key=gemini_key,
            )
        else:
            return ""

        prompt_by_mode = {
            "qa": QA_PROMPT,
            "research": RESEARCH_PROMPT,
            "research_enhanced": ENHANCED_RESEARCH_PROMPT,
            "compare": COMPARE_PROMPT,
            "compare_vs": COMPARE_VS_PROMPT,
            "compare_vs_multi": COMPARE_VS_PROMPT,
            "learning_path": LEARNING_PATH_PROMPT,
            "clips": QA_PROMPT,
            "clips_episodes": QA_PROMPT,
            "full_episode": FULL_EPISODE_QA_PROMPT,
        }
        user_template = prompt_by_mode.get(mode, QA_PROMPT)
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", SYSTEM_GROUNDING_RULES),
                ("user", user_template),
            ]
        )
        chain = prompt | llm | StrOutputParser()
        if mode in ("full_episode", "research_enhanced") and full_episode_hits:
            evidence_block = full_episode_transcript_block(full_episode_hits)
        elif mode in ("compare_vs", "compare_vs_multi") and entity_pair and entity_pair[0] and entity_pair[1]:
            evidence_block = evidence_to_compare_vs_prompt_block(
                entity_pair[0], entity_pair[1], evidence
            )
        else:
            evidence_block = evidence_to_prompt_block(evidence)
        return chain.invoke({"query": query, "evidence": evidence_block})

    def _deterministic_fallback_summary(self, mode: str, evidence: list[Any]) -> str:
        """Provide a deterministic fallback if LLM synthesis fails."""
        if not evidence:
            return "No evidence found."
        if mode in ("clips", "clips_episodes"):
            return "Here are grounded clip candidates with timestamps from retrieved transcript chunks."
        if mode == "research":
            return "This brief highlights recurring themes based on retrieved podcast evidence."
        if mode == "research_enhanced":
            return (
                "Answer synthesized from the full transcript of the dominant episode identified by hybrid "
                "retrieval (subject to model context limits)."
            )
        if mode == "compare":
            return "This comparison uses retrieved evidence to outline similarities and differences."
        if mode == "compare_vs":
            return (
                "This Versus answer combines keyword hits for each subject with semantic retrieval "
                "on your full question to outline similarities and differences."
            )
        if mode == "compare_vs_multi":
            return (
                "This Versus (multi-episode) answer uses hybrid retrieval with episode aggregation on each "
                "subject plus semantic coverage of your full question."
            )
        if mode == "learning_path":
            return "This learning path orders evidence-backed episodes from foundational to advanced."
        if mode == "full_episode":
            return (
                "Answer synthesized from the full retrieved episode transcript (time-ordered chunks), "
                "subject to model context limits."
            )
        return "Answer generated from retrieved podcast evidence with explicit sources."

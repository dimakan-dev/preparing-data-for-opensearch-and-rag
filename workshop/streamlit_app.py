import hashlib
import os
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

import streamlit as st
from dotenv import load_dotenv

from agent import GEMINI_AVAILABLE, AgentService
from agent.types import AgentEvidence, AgentResponse
from feedback_store import append_feedback_record, evidence_fingerprint, utc_now_iso

# Try to import Ollama, but make it optional
try:
    from langchain_ollama import ChatOllama
    OLLAMA_AVAILABLE = True
except ImportError:
    OLLAMA_AVAILABLE = False

load_dotenv()

# Page configuration
st.set_page_config(
    page_title="Vector Podcast Search Engine",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

def get_base_episode_url(metadata: dict) -> str:
    """Get the base episode URL (without timestamp) for uniqueness.
    
    Returns the original url field, or youtube_url if available, or youtube_video_id as fallback.
    """
    # Prefer original url field
    base_url = metadata.get('url')
    if base_url and base_url != 'N/A':
        return base_url
    
    # Fall back to youtube_url if available
    youtube_url = metadata.get('youtube_url')
    if youtube_url:
        return youtube_url
    
    # Last resort: construct from youtube_video_id
    youtube_video_id = metadata.get('youtube_video_id')
    if youtube_video_id:
        return f"https://youtu.be/{youtube_video_id}"
    
    return 'N/A'


def construct_episode_url(metadata: dict) -> str:
    """Construct episode URL with timestamp support.
    
    If timestamp and youtube_video_id exist, constructs a timestamped YouTube URL.
    Otherwise, falls back to the original url field.
    """
    timestamp = metadata.get('timestamp')
    youtube_video_id = metadata.get('youtube_video_id')
    
    # Check if both timestamp and youtube_video_id exist and are not None
    if timestamp is not None and youtube_video_id:
        try:
            # Ensure timestamp is an integer
            timestamp_int = int(timestamp)
            return f"https://youtu.be/{youtube_video_id}?t={timestamp_int}"
        except (ValueError, TypeError):
            # If timestamp conversion fails, fall through to original URL
            pass
    
    # Fall back to base episode URL
    return get_base_episode_url(metadata)


def _format_timestamp(start: int | None, end: int | None) -> str:
    if start is None:
        return "N/A"
    if end is None:
        return f"{start}s"
    return f"{start}s - {end}s"


def _build_timestamp_url(base_url: str | None, timestamp_start: int | None) -> str | None:
    """Append/update timestamp query parameter on a URL."""
    if not base_url:
        return None
    if timestamp_start is None:
        return base_url
    try:
        parsed = urlparse(base_url)
        query = dict(parse_qsl(parsed.query))
        query["t"] = str(int(timestamp_start))
        return urlunparse(parsed._replace(query=urlencode(query)))
    except Exception:
        return base_url


def _youtube_link_for_evidence(
    item: AgentEvidence, episode_catalog: dict[str, dict[str, Any]] | None
) -> str | None:
    """Resolve catalog URL for an evidence row and attach ``t=`` when ``timestamp_start`` is set."""
    if not episode_catalog:
        return None
    cat = episode_catalog.get(item.episode_id, {})
    base_url = cat.get("youtube_url") or cat.get("url")
    if not base_url or base_url == "unknown_episode":
        return None
    return _build_timestamp_url(base_url, item.timestamp_start)


# Avoid re-running the agent on unrelated reruns (e.g. feedback form submit).
_SESSION_CACHED_RUN_KEY = "agent_cached_run_fingerprint"
_SESSION_CACHED_RESPONSE = "agent_cached_agent_response"


def _agent_run_cache_key(
    query: str,
    mode: str,
    model_type: str,
    model_name: str | None,
    k_results: int,
) -> str:
    return hashlib.sha256(
        f"{query}|{mode}|{model_type}|{model_name or ''}|{k_results}".encode()
    ).hexdigest()


# Live status labels for AgentService.on_step (coarse pipeline phases)
_PIPELINE_STEP_LABELS: dict[str, str] = {
    "primary_search": "Searching transcripts…",
    "expansion": "Expanding context…",
    "rerank": "Ranking and deduplicating…",
    "metadata": "Loading episode metadata…",
    "structure": "Building structured output…",
    "synthesis_start": "Synthesizing answer…",
    "synthesis_done": "Finished",
}


def _render_pipeline_trace(debug_info: dict, *, expanded: bool = False) -> None:
    """Show step-by-step pipeline trace for all agent modes (post-hoc)."""
    pt = debug_info.get("pipeline_trace")
    if not pt:
        return
    with st.expander("Agent pipeline (step-by-step)", expanded=expanded):
        st.markdown(f"*{pt.get('summary_line', '')}*")
        for step in pt.get("steps", []):
            sn = step.get("step", "?")
            stage = step.get("stage", "")
            detail = step.get("detail", "")
            oq = step.get("opensearch")
            with st.expander(f"Step {sn} — {stage}", expanded=False):
                st.markdown(detail)
                if oq is not None:
                    with st.expander("OpenSearch query / payload", expanded=False):
                        st.json(oq)


def _render_retrieval_confidence(debug_info: dict[str, Any]) -> None:
    rc = debug_info.get("retrieval_confidence") or {}
    if not rc:
        return
    level = str(rc.get("level") or "medium")
    emoji = {"high": "🟢", "medium": "🟡", "low": "🔴"}.get(level, "⚪")
    with st.expander(f"{emoji} Retrieval confidence — {level.title()}", expanded=False):
        st.markdown(rc.get("summary", ""))
        st.caption(f"Numeric heuristic: `{rc.get('score_0_1')}` (not a probability).")
        for line in rc.get("rationale_lines") or []:
            st.markdown(f"- {line}")
        with st.expander("Details", expanded=False):
            st.json(rc.get("details") or {})


def _render_feedback_form(
    *,
    query: str,
    input_mode: str,
    response: AgentResponse,
) -> None:
    chunk_ids = [e.chunk_id for e in response.evidence]
    fp = hashlib.sha256(
        f"{query}|{input_mode}|{response.mode}|{response.summary[:400]}|{chunk_ids}".encode()
    ).hexdigest()[:24]
    conf = (response.debug_info.get("retrieval_confidence") or {}).get("score_0_1")

    st.subheader("Feedback")
    st.caption(
        "Saved locally to `workshop/data/feedback.jsonl` (gitignored). Feedback may "
        "contain personal information in queries or comments."
    )
    with st.form("feedback_form", clear_on_submit=True):
        rating = st.radio(
            "Was this helpful?",
            ["helpful", "not_helpful"],
            horizontal=True,
            format_func=lambda x: "👍 Helpful" if x == "helpful" else "👎 Not helpful",
        )
        comment = st.text_area("Optional comment", max_chars=2000, height=80)
        submitted = st.form_submit_button("Submit feedback")
        if submitted:
            append_feedback_record(
                {
                    "ts": utc_now_iso(),
                    "query": query,
                    "input_mode": input_mode,
                    "resolved_mode": response.mode,
                    "retrieval_strategy": response.retrieval_strategy,
                    "llm_provider": response.llm_provider,
                    "llm_model": response.llm_model,
                    "rating": rating,
                    "comment": (comment or "").strip() or None,
                    "evidence_fingerprint": evidence_fingerprint(chunk_ids),
                    "response_fingerprint": fp,
                    "retrieval_confidence_0_1": conf,
                }
            )
            if hasattr(st, "toast"):
                st.toast("Feedback saved — thanks.")
            else:
                st.success("Feedback saved — thanks.")


def _render_evidence(
    evidence: list[AgentEvidence],
    *,
    show_retrieval_leg: bool = False,
    episode_catalog: dict[str, dict[str, Any]] | None = None,
) -> None:
    st.subheader("📌 Supporting Evidence")
    for item in evidence:
        if show_retrieval_leg and getattr(item, "source_leg", None):
            st.caption(f"Retrieval leg: `{item.source_leg}`")
        st.markdown(
            (
                f"**{item.episode_title}**  \n"
                f"Timestamp: `{_format_timestamp(item.timestamp_start, item.timestamp_end)}`  \n"
                f"Speaker: `{item.speaker or 'N/A'}`  \n"
                f"> {item.quote}"
            )
        )
        yt = _youtube_link_for_evidence(item, episode_catalog)
        if yt:
            link_label = (
                "▶️ Open at timestamp on YouTube"
                if item.timestamp_start is not None
                else "▶️ Open episode on YouTube"
            )
            st.markdown(f"[{link_label}]({yt})")
        st.markdown("---")


def _render_structured(response: AgentResponse) -> None:
    episode_catalog = response.structured_data.get("episode_catalog", {})
    if response.mode in ("clips", "clips_episodes"):
        st.subheader("🎬 Candidate Clips")
        if response.mode == "clips_episodes":
            agg = response.structured_data.get("distinct_episodes_keyword_agg") or []
            if agg:
                with st.expander("Episodes with keyword matches (distinct titles)", expanded=False):
                    st.caption(
                        "From OpenSearch `terms` aggregation on `title.keyword` — useful when top chunks "
                        "would otherwise skew toward one episode."
                    )
                    for bucket in agg:
                        title = bucket.get("key", "")
                        count = bucket.get("doc_count", 0)
                        st.markdown(f"- **{title}** — {count} chunk(s)")
        for clip in response.structured_data.get("clips", []):
            catalog = episode_catalog.get(clip.get("episode_id"), {})
            base_url = catalog.get("youtube_url") or catalog.get("url")
            deep_link = _build_timestamp_url(base_url, clip.get("timestamp_start"))
            st.markdown(
                (
                    f"**{clip['episode_title']}**  \n"
                    f"Timestamp: `{_format_timestamp(clip.get('timestamp_start'), clip.get('timestamp_end'))}`  \n"
                    f"Excerpt: {clip.get('excerpt', '')}  \n"
                    f"Reason: {clip.get('reason', '')}"
                )
            )
            if deep_link:
                st.markdown(f"[▶️ Open clip at timestamp]({deep_link})")
            st.markdown("---")
    elif response.mode in ("compare", "compare_vs", "compare_vs_multi"):
        comparison = response.structured_data.get("comparison", {})
        if response.mode == "compare_vs_multi":
            title = "⚖️ Versus (multi-episode) — aggs + diversified episodes per leg"
        elif response.mode == "compare_vs":
            title = "⚖️ Versus (keyword per subject + semantic)"
        else:
            title = "⚖️ Comparison"
        st.subheader(title)
        st.markdown(f"**A:** {comparison.get('target_a', 'Target A')}")
        st.markdown(f"**B:** {comparison.get('target_b', 'Target B')}")
        st.markdown("**Similarities**")
        for item in comparison.get("similarities", []):
            st.markdown(f"- {item}")
        st.markdown("**Differences**")
        for item in comparison.get("differences", []):
            st.markdown(f"- {item}")
        for target, target_evidence in comparison.get("evidence_by_target", {}).items():
            if response.mode == "compare_vs_multi":
                expander_title = f"Hybrid + episode aggs — {target}"
            elif response.mode == "compare_vs":
                expander_title = f"Keyword multi_match — {target}"
            else:
                expander_title = f"Evidence: {target}"
            with st.expander(expander_title, expanded=False):
                for item in target_evidence:
                    st.markdown(
                        (
                            f"**{item.get('episode_title', 'Unknown')}**  \n"
                            f"Timestamp: `{_format_timestamp(item.get('timestamp_start'), item.get('timestamp_end'))}`  \n"
                            f"> {item.get('quote', '')}"
                        )
                    )
        sem_ev = comparison.get("semantic_evidence") or []
        if sem_ev:
            with st.expander("Semantic leg (full comparison question)", expanded=False):
                cap = (
                    "Hybrid semantic + keyword with episode aggs — same multi-episode pattern as the subject legs."
                    if response.mode == "compare_vs_multi"
                    else "Vector similarity on your full question — complements the two keyword legs."
                )
                st.caption(cap)
                for item in sem_ev:
                    st.markdown(
                        (
                            f"**{item.get('episode_title', 'Unknown')}**  \n"
                            f"Timestamp: `{_format_timestamp(item.get('timestamp_start'), item.get('timestamp_end'))}`  \n"
                            f"> {item.get('quote', '')}"
                        )
                    )
    elif response.mode == "learning_path":
        st.subheader("🧭 Learning Path")
        for item in response.structured_data.get("learning_path", []):
            catalog = episode_catalog.get(item.get("episode_id"), {})
            base_url = catalog.get("youtube_url") or catalog.get("url")
            deep_link = _build_timestamp_url(base_url, item.get("timestamp_start"))
            st.markdown(
                (
                    f"{item['order']}. **{item['episode_title']}**  \n"
                    f"Timestamp: `{_format_timestamp(item.get('timestamp_start'), item.get('timestamp_end'))}`  \n"
                    f"Reason: {item.get('reason', '')}"
                )
            )
            if deep_link:
                st.markdown(f"[▶️ Open step]({deep_link})")
    elif response.mode == "research":
        st.subheader("🧪 Research Evidence Groups")
        groups = response.structured_data.get("research_groups", {})
        for episode_title, group_items in groups.items():
            with st.expander(episode_title, expanded=False):
                for item in group_items:
                    st.markdown(
                        (
                            f"Timestamp: `{_format_timestamp(item.get('timestamp_start'), item.get('timestamp_end'))}`  \n"
                            f"> {item.get('quote', '')}"
                        )
                    )
    elif response.mode == "research_enhanced":
        enh = response.structured_data.get("enhanced_research") or {}
        if enh.get("note"):
            st.info(enh["note"])
        st.subheader("🧪 Discovery — grouped snippets")
        groups = response.structured_data.get("research_groups", {})
        for episode_title, group_items in groups.items():
            with st.expander(episode_title, expanded=False):
                for item in group_items:
                    st.markdown(
                        (
                            f"Timestamp: `{_format_timestamp(item.get('timestamp_start'), item.get('timestamp_end'))}`  \n"
                            f"> {item.get('quote', '')}"
                        )
                    )
        fe = response.structured_data.get("full_episode") or {}
        title = fe.get("episode_title") or fe.get("resolved_title") or "Unknown"
        n = int(fe.get("chunk_count") or 0)
        st.subheader("📼 Episode used for synthesis (full transcript)")
        st.markdown(
            f"**{title}** — **{n}** chunk(s) in time order fed to the model (same cap as **Ask full episode**: "
            "`FULL_EPISODE_MAX_CHARS`)."
        )
    elif response.mode == "full_episode":
        fe = response.structured_data.get("full_episode") or {}
        title = fe.get("episode_title") or fe.get("resolved_title") or "Unknown"
        n = int(fe.get("chunk_count") or 0)
        st.subheader("📼 Full episode context")
        st.markdown(
            f"**{title}** — loaded **{n}** transcript chunk(s) in time order for synthesis. "
            "The evidence list below shows up to 50 excerpts; the model prompt uses the full concatenated "
            "transcript up to `FULL_EPISODE_MAX_CHARS`."
        )


def _render_episode_overview(response: AgentResponse) -> None:
    st.subheader("📚 Relevant Episodes/Sources")
    episode_catalog = response.structured_data.get("episode_catalog", {})
    seen = set()
    for item in response.evidence:
        episode_key = f"{item.episode_title}:{item.episode_id}"
        if episode_key in seen:
            continue
        seen.add(episode_key)

        catalog = episode_catalog.get(item.episode_id, {})
        title = catalog.get("title") or item.episode_title
        youtube_url = catalog.get("youtube_url")
        fallback_url = catalog.get("url")
        image_url = catalog.get("image_url")
        link_url = youtube_url or fallback_url

        img_col, info_col = st.columns([1, 4])
        with img_col:
            if image_url:
                st.image(image_url, width=150)
            else:
                st.info("📄")
        with info_col:
            if link_url and link_url != "unknown_episode":
                st.markdown(f"**[{title}]({link_url})**")
                if youtube_url:
                    st.markdown(f"[▶️ Watch on YouTube]({youtube_url})")
            else:
                st.markdown(f"**{title}**")
        st.markdown("---")


# Sidebar configuration
with st.sidebar:
    st.header("⚙️ Configuration")
    
    # Model selection
    model_options = []
    if OLLAMA_AVAILABLE:
        model_options.append("Ollama")
    if os.getenv("OPENAI_API_KEY"):
        model_options.append("OpenAI")
    if os.getenv("GEMINI_API_KEY"):
        model_options.append("Gemini")
    
    if not model_options:
        st.error("No LLM models available. Please configure Ollama or OpenAI API key.")
        st.stop()
    
    model_type = st.selectbox("Select LLM Provider", model_options)
    
    # Model-specific settings
    ollama_model = None
    openai_model = None
    gemini_model = None
    if model_type == "Ollama":
        ollama_model = st.selectbox(
            "Ollama Model",
            ["llama3", "llama3.2", "llama3.1", "mistral", "neural-chat"],
            index=0
        )
    elif model_type == "OpenAI":
        openai_model = st.selectbox(
            "OpenAI Model",
            ["gpt-3.5-turbo", "gpt-4", "gpt-4-turbo-preview"],
            index=0
        )
    elif model_type == "Gemini":
        gemini_model = st.selectbox(
            "Gemini Model",
            [
                "gemini-3.1-pro-preview",
                "gemini-2.5-flash",
                "gemini-2.0-flash",
                "gemini-2.0-flash-lite",
                "gemini-1.5-flash"
            ],
            index=0,
        )
        if not GEMINI_AVAILABLE:
            st.warning(
                "⚠️ Gemini needs `langchain-google-genai`. Install with: "
                "`pip install langchain-google-genai`"
            )
    
    if not OLLAMA_AVAILABLE and model_type == "Ollama":
        st.warning("⚠️ Ollama not available. Install with: `pip install langchain-ollama`")
    
    # Search parameters
    st.header("🔍 Search Parameters")
    k_results = st.slider("Number of results (k)", min_value=1, max_value=20, value=6)
    mode = st.selectbox(
        "Agent Mode",
        [
            "Auto",
            "Ask",
            "Ask full episode",
            "Research",
            "Enhanced Research",
            "Find Clips",
            "Find Clips (multi-episode)",
            "Compare",
            "Versus",
            "Versus (multi-episode)",
            "Learning Path",
        ],
        index=0,
    )
    if mode == "Ask full episode":
        st.caption(
            "Loads **all transcript chunks** for one episode (time-ordered), then answers. "
            "Use `episode:Partial Title` or `title:…` to pick the show; otherwise the top hybrid hit "
            "chooses the episode. Set `FULL_EPISODE_MAX_CHARS` to raise the synthesis cap (default 120k)."
        )
    if mode == "Enhanced Research":
        st.caption(
            "**Hybrid search** finds relevant chunks (like Research), picks the **dominant episode**, then "
            "loads its **full transcript** for a deeper, more technical answer. Use `episode:` / `title:` to "
            "force a specific show. Respects `FULL_EPISODE_MAX_CHARS`."
        )
    
    st.header("ℹ️ About")
    st.markdown("""
    This RAG (Retrieval-Augmented Generation) application:
    - Searches your OpenSearch index using semantic and/or keyword similarity
    - Generates responses using LLMs (Ollama, OpenAI, or Gemini with `GEMINI_API_KEY`)
    - Provides source citations from retrieved documents
    """)

# Main content
st.title("🔍 Vector Podcast: Agentic Search")
st.markdown("Ask questions and get AI-powered answers based on your indexed documents.")

# Query input
query = st.text_input(
    "Enter your question:",
    placeholder="e.g., What has Vector Podcast said about hybrid search, and what practical guidance keeps coming up?",
    key="query_input"
)

if query:
    model_name = ollama_model if model_type == "Ollama" else openai_model if model_type == "OpenAI" else gemini_model
    run_fingerprint = _agent_run_cache_key(query, mode, model_type, model_name, k_results)
    cached_fp = st.session_state.get(_SESSION_CACHED_RUN_KEY)
    cached_response = st.session_state.get(_SESSION_CACHED_RESPONSE)

    if cached_fp == run_fingerprint and cached_response is not None:
        response = cached_response
    else:
        try:
            if hasattr(st, "status"):
                with st.status("Running agent workflow…", expanded=False) as run_status:

                    def on_step(phase: str, payload: dict[str, Any]) -> None:
                        label = _PIPELINE_STEP_LABELS.get(phase, phase)
                        if phase == "synthesis_done":
                            run_status.update(label=label, state="complete")
                        else:
                            run_status.update(label=label, state="running")

                    service = AgentService(model_type=model_type, model_name=model_name)
                    response = service.run(
                        query=query,
                        mode=mode,
                        top_k=k_results,
                        on_step=on_step,
                    )
            else:
                with st.spinner("Running agent workflow..."):
                    service = AgentService(model_type=model_type, model_name=model_name)
                    response = service.run(query=query, mode=mode, top_k=k_results)
        except Exception as e:
            st.error(f"Agent execution error: {str(e)}")
            st.exception(e)
            st.stop()

        st.session_state[_SESSION_CACHED_RUN_KEY] = run_fingerprint
        st.session_state[_SESSION_CACHED_RESPONSE] = response

    _render_pipeline_trace(response.debug_info, expanded=False)

    if not response.evidence:
        st.warning("No results found for your query.")
        st.subheader("💬 AI Response")
        _render_retrieval_confidence(response.debug_info)
        synth = response.debug_info.get("synthesis_route", "")
        if response.llm_provider:
            mm = response.llm_model or "default"
            llm_line = f"**LLM:** {response.llm_provider} · `{mm}`"
            if synth == "deterministic_fallback":
                llm_line += " · *template fallback (chat model not invoked)*"
            elif synth == "llm":
                llm_line += " · *chat model*"
            st.markdown(llm_line)
        st.markdown(response.summary)
        _render_feedback_form(query=query, input_mode=mode, response=response)
        with st.expander("🔍 Debug Info", expanded=False):
            st.json(response.debug_info)
    else:
        _render_episode_overview(response)
        st.divider()

        st.subheader("💬 AI Response")
        _render_retrieval_confidence(response.debug_info)
        synth = response.debug_info.get("synthesis_route", "")
        llm_line = ""
        if response.llm_provider:
            mm = response.llm_model or "default"
            llm_line = f"**LLM:** {response.llm_provider} · `{mm}`"
            if synth == "deterministic_fallback":
                llm_line += " · *template fallback (chat model not invoked)*"
            elif synth == "llm":
                llm_line += " · *chat model*"
        if llm_line:
            st.markdown(llm_line)
        st.markdown(response.summary)
        cap = (
            f"Resolved mode: `{response.mode}` | Retrieval: `{response.retrieval_strategy}`"
        )
        if synth:
            cap += f" | Synthesis: `{synth}`"
        pt = response.debug_info.get("pipeline_trace") or {}
        n = pt.get("total_steps")
        if n:
            cap += f" | **{n} pipeline steps** (see step-by-step expander above)"
        st.caption(cap)
        st.divider()

        _render_structured(response)
        st.divider()
        _render_evidence(
            response.evidence,
            show_retrieval_leg=(response.mode in ("compare_vs", "compare_vs_multi")),
            episode_catalog=response.structured_data.get("episode_catalog"),
        )

        _render_feedback_form(query=query, input_mode=mode, response=response)

        with st.expander("🔍 Debug Info", expanded=False):
            st.json(response.debug_info)

else:
    st.info("👆 Enter a question above to start searching and generating responses.")

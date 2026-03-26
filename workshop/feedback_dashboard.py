"""Read-only dashboard for workshop feedback (run on a second port during webinars).

Example (from repo root, with ``workshop`` on PYTHONPATH, or from ``workshop/``):

    streamlit run feedback_dashboard.py --server.port 8502

Keep the main search app on 8501 and share this tab when reviewing aggregate feedback.
"""

from __future__ import annotations

import csv
import io
from collections import Counter

import altair as alt
import pandas as pd
import streamlit as st

from feedback_store import feedback_path, load_feedback_rows

st.set_page_config(
    page_title="Workshop feedback",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _truncate(s: str | None, n: int) -> str:
    if not s:
        return ""
    s = str(s)
    return s if len(s) <= n else s[: n - 1] + "…"


def _rows_to_csv(rows: list[dict]) -> str:
    if not rows:
        return ""
    fieldnames: list[str] = sorted({k for r in rows for k in r.keys()})
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=fieldnames, extrasaction="ignore")
    w.writeheader()
    for r in rows:
        w.writerow({k: r.get(k) for k in fieldnames})
    return buf.getvalue()


def _style_rating_column(series: pd.Series) -> list[str]:
    """Green for helpful, red for not_helpful (Pandas Styler cell CSS)."""
    styles: list[str] = []
    for x in series:
        if x == "not_helpful":
            styles.append("color: #c62828; font-weight: 600")
        elif x == "helpful":
            styles.append("color: #2e7d32; font-weight: 600")
        else:
            styles.append("")
    return styles


_RATING_SCALE = alt.Scale(
    domain=["helpful", "not_helpful"],
    range=["#2e7d32", "#c62828"],
)


def _bucket_ts(ts: pd.Series) -> pd.Series:
    """Floor timestamps to a bucket size from the span of the data."""
    if ts.empty:
        return ts
    span_s = (ts.max() - ts.min()).total_seconds()
    if span_s <= 0:
        return ts.dt.floor("1min")
    if span_s < 3600 * 6:
        return ts.dt.floor("15min")
    if span_s < 3600 * 24 * 14:
        return ts.dt.floor("1h")
    return ts.dt.floor("1D")


def _feedback_annotated_df(rows: list[dict]) -> pd.DataFrame | None:
    """Parsed timestamps, resolved_mode, rating in {helpful, not_helpful}, time buckets."""
    df = pd.DataFrame(rows)
    if df.empty:
        return None
    df = df.copy()
    df["ts"] = pd.to_datetime(df["ts"], utc=True, errors="coerce")
    df = df.dropna(subset=["ts"])
    df["rating"] = df["rating"].astype(str)
    df = df[df["rating"].isin(["helpful", "not_helpful"])]
    if df.empty:
        return None
    df["resolved_mode"] = df["resolved_mode"].fillna("unknown").astype(str)
    df["bucket"] = _bucket_ts(df["ts"])
    return df


def _render_mode_outcome_summary(df: pd.DataFrame) -> None:
    """Grouped vertical bars: helpful and not_helpful side by side per resolved mode."""
    agg = (
        df.groupby(["resolved_mode", "rating"])
        .size()
        .reset_index(name="count")
    )
    mode_order = (
        df.groupby("resolved_mode")
        .size()
        .sort_values(ascending=False)
        .index.tolist()
    )
    chart = (
        alt.Chart(agg)
        .mark_bar()
        .encode(
            x=alt.X(
                "resolved_mode:N",
                sort=mode_order,
                title="Resolved mode",
                axis=alt.Axis(labelAngle=-35, labelLimit=200),
            ),
            xOffset=alt.XOffset(
                "rating:N",
                sort=["helpful", "not_helpful"],
                title="",
            ),
            y=alt.Y("count:Q", title="Feedback count"),
            color=alt.Color("rating:N", title="", scale=_RATING_SCALE),
            tooltip=[
                alt.Tooltip("resolved_mode:N", title="Mode"),
                alt.Tooltip("rating:N", title="Rating"),
                alt.Tooltip("count:Q", title="Count"),
            ],
        )
        .properties(height=320)
    )
    st.altair_chart(chart, use_container_width=True)

    st.caption("Success rate by mode (among thumbs up/down only).")
    summary = df.groupby("resolved_mode").agg(
        n=("rating", "count"),
        pct_helpful=("rating", lambda s: round(100.0 * (s == "helpful").mean(), 1)),
    )
    summary = summary.sort_values("n", ascending=False)
    st.dataframe(summary, use_container_width=True)


def _render_mode_outcome_timeseries(df: pd.DataFrame) -> None:
    """Per resolved mode: grouped vertical bars (helpful | not_helpful) per time bucket."""
    counts = (
        df.groupby(["bucket", "resolved_mode", "rating"])
        .size()
        .reset_index(name="count")
    )
    if counts.empty:
        return
    mode_order = (
        df.groupby("resolved_mode")
        .size()
        .sort_values(ascending=False)
        .index.tolist()
    )
    n_modes = len(mode_order)
    facet_cols = 2 if n_modes > 1 else 1
    row_height = 140

    chart = (
        alt.Chart(counts)
        .mark_bar()
        .encode(
            x=alt.X("bucket:T", title="Time (UTC)"),
            xOffset=alt.XOffset(
                "rating:N",
                sort=["helpful", "not_helpful"],
                title="",
            ),
            y=alt.Y("count:Q", title="Count"),
            color=alt.Color(
                "rating:N",
                title="",
                scale=_RATING_SCALE,
                legend=alt.Legend(orient="top"),
            ),
            tooltip=[
                alt.Tooltip("bucket:T", title="Bucket"),
                alt.Tooltip("resolved_mode:N", title="Mode"),
                alt.Tooltip("rating:N", title="Rating"),
                alt.Tooltip("count:Q", title="Count"),
            ],
        )
        .properties(width=400, height=row_height)
        .facet(
            facet=alt.Facet("resolved_mode:N", sort=mode_order),
            columns=facet_cols,
        )
        .resolve_scale(x="shared", y="independent")
    )
    st.altair_chart(chart, use_container_width=True)


def _feedback_timeseries_df(rows: list[dict]) -> pd.DataFrame | None:
    """Rows sorted by time with cumulative helpful / not_helpful counts."""
    df = pd.DataFrame(rows)
    if df.empty or "ts" not in df.columns:
        return None
    df = df.copy()
    df["ts"] = pd.to_datetime(df["ts"], utc=True, errors="coerce")
    df = df.dropna(subset=["ts"]).sort_values("ts")
    if df.empty:
        return None
    r = df["rating"].astype(str)
    df["_h"] = (r == "helpful").astype(int)
    df["_nh"] = (r == "not_helpful").astype(int)
    df["helpful_cumulative"] = df["_h"].cumsum()
    df["not_helpful_cumulative"] = df["_nh"].cumsum()
    return df[["ts", "helpful_cumulative", "not_helpful_cumulative"]]


def _render_cumulative_timeseries_chart(ts_df: pd.DataFrame) -> None:
    """Green line for helpful, red for not_helpful (Altair)."""
    long_df = ts_df.melt(
        id_vars=["ts"],
        value_vars=["helpful_cumulative", "not_helpful_cumulative"],
        var_name="series",
        value_name="value",
    )
    long_df["series"] = long_df["series"].map(
        {
            "helpful_cumulative": "helpful",
            "not_helpful_cumulative": "not_helpful",
        }
    )
    chart = (
        alt.Chart(long_df)
        .mark_line(strokeWidth=2.5, point=True)
        .encode(
            x=alt.X("ts:T", title="Time (UTC)"),
            y=alt.Y("value:Q", title="Cumulative count"),
            color=alt.Color(
                "series:N",
                title="",
                scale=_RATING_SCALE,
                legend=alt.Legend(orient="top"),
            ),
            tooltip=[
                alt.Tooltip("ts:T", title="Time (UTC)"),
                alt.Tooltip("series:N", title="Series"),
                alt.Tooltip("value:Q", title="Cumulative"),
            ],
        )
        .properties(height=360)
    )
    st.altair_chart(chart, use_container_width=True)


def main() -> None:
    st.title("Workshop feedback dashboard")
    st.caption(
        f"Reading `{feedback_path()}`. Use **Refresh** after new submissions from the search app."
    )

    path = feedback_path()
    with st.sidebar:
        show_full_query = st.checkbox("Show full query text", value=False)
        if st.button("Refresh"):
            st.rerun()

    rows = load_feedback_rows(path)
    if not rows:
        st.info("Waiting for feedback… Submit ratings from the main search app (`streamlit run streamlit_app.py`).")
        return

    total = len(rows)
    helpful = sum(1 for r in rows if r.get("rating") == "helpful")
    not_helpful = sum(1 for r in rows if r.get("rating") == "not_helpful")
    with_comments = sum(1 for r in rows if (r.get("comment") or "").strip())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total responses", total)
    if total:
        c2.metric("% helpful", f"{100.0 * helpful / total:.0f}%")
    else:
        c2.metric("% helpful", "—")
    c3.metric("Thumbs down", not_helpful)
    c4.metric("With comments", with_comments)

    ts_df = _feedback_timeseries_df(rows)
    if ts_df is not None and len(ts_df) > 0:
        st.subheader("Feedback over time (cumulative)")
        st.caption(
            "Running totals after each submission (UTC). Green = helpful, red = not_helpful."
        )
        _render_cumulative_timeseries_chart(ts_df)

    ann = _feedback_annotated_df(rows)
    if ann is not None and len(ann) > 0:
        st.subheader("Resolved mode: helpful vs not helpful")
        st.caption(
            "Two vertical bars per mode (green = helpful, red = not helpful), side by side. "
            "Time buckets adapt to session span (15m → 1h → 1d)."
        )
        _render_mode_outcome_summary(ann)

        st.subheader("Resolved mode over time")
        _render_mode_outcome_timeseries(ann)

    by_model = Counter(str(r.get("llm_model") or "unknown") for r in rows)
    model_df = pd.DataFrame(
        {"llm_model": list(by_model.keys()), "count": list(by_model.values())}
    ).sort_values("count", ascending=False)

    st.subheader("By model")
    st.bar_chart(model_df.set_index("llm_model"))

    st.subheader("Recent feedback")
    tail = list(reversed(rows[-50:]))
    display_rows = []
    for r in tail:
        q = r.get("query") or ""
        display_rows.append(
            {
                "ts": r.get("ts"),
                "rating": r.get("rating"),
                "resolved_mode": r.get("resolved_mode"),
                "llm_model": r.get("llm_model"),
                "query": q if show_full_query else _truncate(q, 72),
                "comment": _truncate((r.get("comment") or "").strip(), 120) or "—",
                "confidence": r.get("retrieval_confidence_0_1"),
            }
        )
    display_df = pd.DataFrame(display_rows)
    styled = display_df.style.apply(_style_rating_column, subset=["rating"])
    st.dataframe(styled, use_container_width=True, hide_index=True)

    with st.expander("Comment wall (full text)"):
        for r in reversed(rows[-30:]):
            c = (r.get("comment") or "").strip()
            if not c:
                continue
            rating = r.get("rating")
            if rating == "not_helpful":
                rating_md = ':red[**not_helpful**]'
            elif rating == "helpful":
                rating_md = ':green[**helpful**]'
            else:
                rating_md = f"`{rating}`"
            st.markdown(f"**{r.get('ts', '')}** — {rating_md}")
            st.markdown(f"> {c}")
            st.markdown("---")

    csv_text = _rows_to_csv(rows)
    st.download_button(
        label="Download CSV (all rows)",
        data=csv_text,
        file_name="workshop_feedback.csv",
        mime="text/csv",
    )


main()

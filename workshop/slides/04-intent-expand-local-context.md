---
marp: true
theme: default
paginate: true
footer: "Agent · Context expansion"
---

# Expand local context

**Intent:** Around **strong** primary hits, pull **neighboring transcript chunks in the same episode** so answers aren’t built from isolated sentences.

---

## What runs

For each of the **top 3** raw hits:

- Query same chunk index with **episode title** (`match_phrase`) and **timestamp window** around the hit’s start (scaled by `before`/`after`, window in seconds).
- Sort by **`timestamp` ascending**, `size = 1 + before + after` (default **±1** neighbor).
- Fallback if filters empty: **`match_phrase` on first ~160 chars of chunk text**.

---

## Semantics

- Primary search finds **the needle**; expansion adds **thread** (setup, payoff, co-reference).
- Cheaper than raising global `top_k` with unrelated episodes.

---

## Debug: `anchor`

Each expansion records **`anchor`**: `episode_title`, `chunk_id`, `timestamp_start` — the **center chunk** the neighbor query was built around (see `opensearch_expansions` in debug).

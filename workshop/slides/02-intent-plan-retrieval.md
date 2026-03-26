---
marp: true
theme: default
paginate: true
footer: "Agent · Plan retrieval"
---

# Plan retrieval

**Intent:** Pick *how* OpenSearch should retrieve chunks—keyword, semantic, or hybrid—without a second model call.

---

## When filters are present

If **speaker** or **episode_title** filters exist → strategy **`metadata_filtered_hybrid`**

- Hybrid search runs, but **keyword** leg uses OpenSearch **filter** clauses for speaker/title.
- Aligns lexical search with structured constraints.

---

## Heuristics from question shape (no filters)

Signals in the query:

| Signal | Example cues | Strategy |
|--------|----------------|----------|
| **Exact / named** | exact, quote, verbatim, timestamp, episode, specific | tends **keyword** |
| **Conceptual** | why, how, theme, pattern, mindset, approach | tends **semantic** |
| **Both** | mixed cues | **hybrid** |
| **Task type** | compare, clips, research | **hybrid** (broader recall) |
| **Default** | neither strong | **hybrid** |

**Clips** still uses **hybrid**, but the **keyword** leg does **not** use the raw sentence: boilerplate is stripped so **`multi_match`** targets the **topic** (see *Search transcripts* slides). Semantic still uses the full question.

---

## Why it matters

- **Keyword** — strong for titles, names, exact phrases.
- **Semantic** — strong for paraphrases and abstract questions.
- **Hybrid** — merges both lists with rank-based boosting, then caps `top_k`.

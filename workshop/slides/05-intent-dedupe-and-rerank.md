---
marp: true
theme: default
paginate: true
footer: "Agent · Dedupe & rerank"
---

# Dedupe and rerank

**Intent:** Turn a **noisy, overlapping** list (primary + expanded chunks) into a **clean, bounded** set for evidence and UI—**in memory**, no extra OpenSearch round.

---

## Step 1 — Dedupe by text prefix

- Normalize whitespace on the **first 240 characters** of chunk text.
- Keep the hit with the **higher score** when two chunks share the same normalized prefix (drops near-duplicates from expansion overlap).

---

## Step 2 — Sort by score

Working set ordered by **retrieval score** (descending).

---

## Step 3 — Merge adjacent segments

If **same episode** and start timestamps within **45 seconds**:

- **Concatenate** text (capped ~1800 chars).
- Keep **max** score; extend **`timestamp_end`** when possible.

Then **truncate** to **`max_results`** (at least `max(6, top_k)` in the service).

---

## Why it matters

- Expansion creates duplicates and micro-fragments; this step **reads like one passage** where the audio is continuous.

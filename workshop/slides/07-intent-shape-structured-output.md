---
marp: true
theme: default
paginate: true
footer: "Agent · Structured output"
---

# Shape structured output by mode

**Intent:** After retrieval, **package** hits/evidence into the **right UI shape**—clips, comparison, path, research groups—not one-size-fits-all JSON.

---

## Evidence spine (`hits_to_evidence`)

All modes share: trim quotes (~450 chars), carry **episode**, **timestamps**, **speaker**, **score**, **chunk_id**.

---

## Clips mode

- Top reranked hits → **clip candidates** with excerpt, timestamps, **reason** string.
- With timestamps: “explicit timestamp anchor for clipping”; without: precision caveat.

---

## Compare mode

- Parses **` vs `** or **` versus `** for **target A / B** labels (defaults if missing).
- Splits evidence **odd/even** into two buckets; fills **template** similarities/differences (grounding still via evidence in synthesis).

---

## Learning path mode

- Sort by score, cap items, then **stable time order** (missing timestamps last).
- Positional **reason** labels: foundational → intermediate → advanced.

---

## Research mode

- **`format_research_grouping`** — evidence **grouped by episode title** for thematic scanning.

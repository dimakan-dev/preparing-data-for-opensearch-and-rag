---
marp: true
theme: default
paginate: true
footer: "Workshop · Agentic search"
---

# Agentic search in this workshop

**Not** “one embedding + one retrieval + one answer.”

The pipeline **routes the task**, **plans retrieval**, **retrieves and widens context**, **cleans and enriches**, then **shapes output**—before any summary.

---

## Pure RAG vs this pipeline (1/2)

*Retrieval & context*

| **Typical “pure RAG”** | **This agent-style flow** |
|------------------------|---------------------------|
| Embed → top‑k → prompt → answer | **Classify intent** (qa, research, clips, compare, learning path) |
| Single retrieval pass | **Choose strategy** (keyword / semantic / hybrid; filters steer the plan) |
| Hits only | **Expand** in-episode neighbors around strong hits |
| One blob of text | **Dedupe & merge** adjacent segments; cap evidence |

---

## Pure RAG vs this pipeline (2/2)

*What you get back*

| **Typical “pure RAG”** | **This agent-style flow** |
|------------------------|---------------------------|
| Answer is the main artifact | **Structured payloads** — clips, compare, path, research groups + **episode catalog** |
| Grounding varies | **Explicit grounding rules** + template fallback if no LLM |

---

## End-to-end workflow

<!-- Source: diagrams/00-workflow-end-to-end.mmd → regenerate: npx @mermaid-js/mermaid-cli -i diagrams/00-workflow-end-to-end.mmd -o diagrams/00-workflow-end-to-end.svg -->

![width:880px](diagrams/00-workflow-end-to-end.svg)

---

## Same diagram — retrieval focus

Where “agentic” work happens **before** generation:

<!-- Source: diagrams/00-workflow-before-llm.mmd -->

![width:920px](diagrams/00-workflow-before-llm.svg)

---

## Why call it “agentic” here?

- **Multiple explicit stages** with different roles (not one opaque retrieve call).
- **Tool-shaped steps** you can inspect in debug: OpenSearch queries, expansion **anchors**, metadata bodies.
- **Task-conditioned behavior** — same index, different **output shape** and prompts by mode.

*Diagrams are pre-rendered **SVG** (Marp does not execute Mermaid in fenced blocks). Edit the `.mmd` files in `diagrams/`, then run **mermaid-cli** as in the HTML comments above.*

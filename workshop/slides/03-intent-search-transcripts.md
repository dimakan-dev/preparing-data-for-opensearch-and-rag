---
marp: true
theme: default
paginate: true
footer: "Agent · Primary search"
---

# Search transcripts (primary retrieval)

**Intent:** Pull the **best transcript chunks** from OpenSearch using the chosen strategy—this is the main evidence-gathering step.

---

## Keyword path

- **`multi_match`** on `content` (boosted), `title`, `description`, `speaker`.
- Optional **filters** in the bool query for speaker/title when strategy requires it.
- Returns scored document hits → **`AgentHit`** (text, timestamps, episode id, score).
- **Find clips**–style requests use a **topic-only** string for this leg (see next slide); generic words like *find* would otherwise dominate scoring.

---

## Semantic path

- **HuggingFace embeddings** + LangChain **`OpenSearchVectorSearch`**.
- Similarity search on **`content_vector`**, text from **`content`**, metadata attached.
- Exact kNN JSON is produced inside LangChain; debug payload describes parameters.

---

## Hybrid path

1. Run semantic with **`k ≈ 2 × top_k`** (wider pool).
2. Run keyword with same **`k`** (keyword leg may use filters for metadata_filtered variant). For **clips**, the keyword leg uses the **same topic-only** query as in the keyword-only path; semantic still uses the **full** user question.
3. **Merge** by `episode_id:chunk_id`: each hit gets score **+ rank boost** from its list.
4. Sort, **post-filter** by speaker/title if needed, **truncate** to `top_k`.

---

## Clips: topic-only keyword query

**Problem:** Phrases like *“Find clips about Qdrant”* add **high-frequency** tokens to **`multi_match`**. Words such as *find* or *clip* match many episodes; the **rare** signal (e.g. *Qdrant*) gets drowned out.

**Approach:** For **clips** intent, **`clips_keyword_query`** strips UI boilerplate (e.g. *find clips*, *about*) and stopwords. **Semantic** search still embeds the **full** query for recall; only the **lexical** leg is narrowed.

**Verify:** Debug payload may include **`keyword_query`** when it differs from the original string—use it to audit what actually hit OpenSearch.

---

## Debug payload

Primary search records **index**, **strategy**, and **queries** (keyword body and/or semantic description) for workshop transparency. When **`keyword_query`** is present, compare it to the user question to see the **clips** lexical narrowing.

---
marp: true
theme: default
paginate: true
footer: "Agent · Episode metadata"
---

# Resolve episode metadata

**Intent:** Enrich retrieval with **canonical episode records**—URLs, art, descriptions—so the UI and citations are usable, not just raw chunk fields.

---

## OpenSearch lookup

- **Inputs:** distinct `episode_id`s and **titles** from reranked hits.
- **Query:** `bool` **`should`** with `terms` on **`url.keyword`** and **`match_phrase`** on each title; **`minimum_should_match: 1`**.
- **Size:** scales with number of ids/titles (floor 10).

---

## What gets stored per episode

Examples: **title**, **guest**, **published_date**, **tags**, **description**, **url**, **youtube_url**, **`image_url`**.

---

## `episode_catalog` in the response

The service **merges** hit metadata with lookup results so each episode id gets the best available **youtube_url**, **image_url**, and **page url** for cards and links.

---

## Debug

`opensearch_metadata_lookup` carries **index** + request **body** for the workshop UI.

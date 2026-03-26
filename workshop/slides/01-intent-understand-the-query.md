---
marp: true
theme: default
paginate: true
footer: "Agent · Understand the query"
---

# Understand the query

**Intent:** Decide *what kind of task* this is and *what constraints* the user implied—before any search.

---

## Mode classification (`auto`)

Heuristic keyword scan on the question:

- **compare** — compare, vs, versus, difference, how did…, in contrast
- **clips** — clip, timestamps, best moments, find clips, exact moment
- **learning_path** — learning path, roadmap, beginner, watch first, start with
- **research** — themes, overview, synthesize, survey, recurring ideas…
- **qa** — default when nothing else matches

---

## Resolving UI mode vs classifier

- User picks **Ask / Research / Find clips / Compare / Learning path**, or **Auto**.
- **Auto** → classifier above picks the internal mode.
- Explicit UI mode **overrides** auto (mapped: `ask`→`qa`, `find_clips`→`clips`, etc.).

---

## Query filters (lightweight)

Parsed from the text with regex:

- `speaker:` or `guest:` → restrict to that speaker string
- `episode:` or `title:` → substring match on episode title

These flow into retrieval and post-filtering—not a separate LLM step.

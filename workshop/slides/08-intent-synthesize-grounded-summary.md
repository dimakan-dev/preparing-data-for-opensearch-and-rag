---
marp: true
theme: default
paginate: true
footer: "Agent · Grounded synthesis"
---

# Synthesize a grounded summary

**Intent:** Turn evidence into a **readable answer** while **refusing to invent** episodes, timestamps, or facts—LLM when configured, **deterministic fallback** otherwise.

---

## System rules (all LLM calls)

- Stay **grounded** in provided evidence only.
- **No invented** episode titles or timestamps.
- Admit **weak or incomplete** evidence explicitly.
- **Concise**, demo-friendly tone.

---

## Mode-specific user prompts

| Mode | Emphasis |
|------|----------|
| **qa** / **clips** | Short answer, 3–5 sentences, uncertainty |
| **research** | Themes, subtopics, gaps |
| **compare** | Similarities, differences, uneven coverage |
| **learning_path** | Beginner→advanced path, weak progression caveat |

Evidence is rendered as a **single block** (episode, timestamp, speaker, quote per line).

---

## Providers

- **OpenAI** (`ChatOpenAI`) or **Ollama** (`ChatOllama`) when available and `model_type` matches.
- Otherwise **`_deterministic_fallback_summary`** — short mode-aware stub strings.

---

## Output

**`summary`** string + **`synthesis_route`**: `llm` vs `deterministic_fallback` in debug.

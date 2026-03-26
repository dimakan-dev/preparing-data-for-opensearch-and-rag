"""Prompt templates for grounded synthesis only."""

SYSTEM_GROUNDING_RULES = """
You are a podcast research assistant. You must stay grounded in provided evidence.

Hard requirements:
- Do not invent episode titles.
- Do not invent timestamps.
- Only use facts from the evidence.
- If evidence is weak or incomplete, explicitly say so.
- Prefer concise, scannable output for demo usage.
""".strip()


QA_PROMPT = """
Question: {query}

Evidence:
{evidence}

Write a concise answer (3-5 sentences) with direct grounding in the evidence.
Mention uncertainty if evidence does not fully answer the question.
""".strip()


FULL_EPISODE_QA_PROMPT = """
Question: {query}

Full episode transcript (time-ordered chunks; may end with a truncation notice if very long):
{evidence}

Write a thorough, well-structured answer grounded in this transcript. Prefer definitions, steps, and
examples as spoken. If the transcript was truncated and you cannot fully answer, say so explicitly.
""".strip()


RESEARCH_PROMPT = """
User request: {query}

Evidence:
{evidence}

Produce a research brief with:
1) recurring themes
2) notable subtopics
3) caveats or evidence gaps
Keep it concise and grounded.
""".strip()


ENHANCED_RESEARCH_PROMPT = """
User request: {query}

Full episode transcript (time-ordered chunks; may end with a truncation notice if very long):
{evidence}

This mode uses the **entire** episode transcript (not just top search snippets) so you can give a
**technical, precise answer**: definitions, how concepts connect, tools or practices mentioned, and
anything that directly addresses the question.

Requirements:
- Lead with a direct answer to the question; then add structure (bullets or short sections) if helpful.
- Prefer concrete terminology, mechanisms, and examples as spoken in the transcript.
- If the topic appears only briefly or the transcript was truncated, say so explicitly.
Stay grounded in the transcript only.
""".strip()


COMPARE_PROMPT = """
Compare request: {query}

Evidence:
{evidence}

Provide:
- key similarities
- key differences
- confidence caveats if evidence coverage is uneven
Use only provided evidence.
""".strip()


COMPARE_VS_PROMPT = """
Versus request (two subjects + dual keyword retrieval + semantic retrieval on the full question): {query}

Evidence (three sections — use each section for what it represents):
{evidence}

Provide:
- key similarities between the two subjects
- key differences, citing which retrieval type supports each point when possible (keyword vs semantic)
- explicit caveats if keyword evidence is one-sided or semantic coverage differs from keyword hits
Use only provided evidence.
""".strip()


LEARNING_PATH_PROMPT = """
Learning path request: {query}

Evidence:
{evidence}

Create a beginner-to-advanced learning path explanation using only provided episodes/clips.
If progression confidence is weak, say so.
""".strip()


INTENT_CLASSIFICATION_PROMPT = """
Classify the user's intent for a podcast transcript assistant.

Labels (pick exactly one):
- qa — A narrow factual answer (who/what/when), a single definition, or one specific question.
- research — Broad themes, survey, overview, or "what has the podcast said about X" across many episodes.
- clips — Find moments, timestamps, highlights, exact clips, or "when did they say".
- compare — Compare or contrast two things (vs, difference, versus, how X differs from Y).
- learning_path — User wants to learn or study a topic: phrases like "I want to learn about…", "teach me",
  "where should I start", "what to watch first", beginner-to-advanced order, roadmap, or structured progression.

User message:
{query}

Reply with a single JSON object only, no markdown: {{"intent":"<one of: qa,research,clips,compare,learning_path>"}}
""".strip()

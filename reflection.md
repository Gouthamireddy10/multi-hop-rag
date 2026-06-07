# Reflection (≤200 words)

**Architecture decisions:** I split the pipeline into a fan-out → aggregate →
fan-in DAG: each question independently produces a structured answer, then an
LLM generates multiple targeted Wikipedia search queries per question (rather
than relying on a single fixed query) to fetch a richer page pool from the
database. Chunking and embedding run as *global* steps over the combined pool,
scoped back per-question at retrieval time via `question_id` metadata
filtering plus MMR re-ranking (λ = 0.6) to suppress near-duplicate chunks.
This kept the vector store reusable while preserving per-question isolation —
when that isolation broke (Bug #1), the architecture made the failure mode
legible rather than catastrophic.

**What I'd improve with more time:** right now the structured-output code
(`q1`–`q5_fetch_structured_data.py`) is static and hand-written per question.
With more time, I'd add an LLM/agent layer that reads a question and generates
the structured-extraction logic generically, instead of one bespoke script per
query — then chain query understanding → structured extraction → retrieval →
generation automatically, so a user could simply drop in a new question and
run the whole pipeline end to end without editing any code.

**What surprised me:** how *silently* the `question_id` bug failed — Q1's
filter accidentally "succeeded," masking the broken safety net until
embedding-space overlap made the wrong question's chunks win outright for Q2.

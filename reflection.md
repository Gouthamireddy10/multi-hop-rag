# Reflection (≤200 words)

**Architecture decisions:** I split the pipeline into a fan-out → aggregate →
fan-in DAG: each question independently produces a structured answer and
generates its own Wikipedia search queries, but chunking and embedding run as
*global* steps over the combined pool, scoped back per-question at retrieval
time via `question_id` metadata filtering plus MMR re-ranking (λ = 0.6) to
suppress near-duplicate chunks. This kept the vector store reusable while
preserving per-question isolation — when that isolation broke (Bug #1), the
architecture made the failure mode legible rather than catastrophic.

**What I'd improve with more time:** widen Wikipedia retrieval beyond
season-overview pages toward match-report-level sources for Q2/Q4, since both
hit a genuine content ceiling — the season articles simply don't discuss
individual matches in the depth the questions need. I'd also add automatic
prompt-size estimation before LLM calls rather than discovering the 12K-token
cap via 413 errors.

**What surprised me:** how *silently* the `question_id` bug failed — Q1's
filter accidentally "succeeded" by matching everything, masking the broken
safety net until embedding-space overlap (2024 vs. 2025 IPL content) made the
wrong question's chunks win outright for Q2.

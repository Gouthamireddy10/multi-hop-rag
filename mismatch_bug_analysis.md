# Failure Mode: `question_id` Mismatch (Pipeline-Wide)

## The bug

Every chunk fetched and embedded for **every** question (q1–q5) is tagged
`"question_id": "q1"` in its metadata — a hardcoded literal that was copy-pasted
across the per-question Wikipedia fetch scripts and never updated for q2–q5.

Verified directly against the vector store:

```
Total chunks in collection: 647
question_id values in DB:   {'q1': 647}
```

All 647 chunks (originally fetched across all 5 questions' separate runs) live in
**one shared Chroma collection** (`ipl_wikipedia_chunks`), and **100% of them**
carry the same `question_id: "q1"` tag — regardless of which question they were
actually fetched for.

## Why retrieval doesn't immediately fall over

`query_chroma_with_fallback()` tries filters in this order:

1. `question_id == <QUESTION_ID> AND source_type == <type>`
2. `question_id == <QUESTION_ID>` only
3. no filter at all

**For Q1** (`QUESTION_ID = "q1"`): the filter matches *every* chunk in the
collection, since they're all mistagged `"q1"`. The filter "succeeds" and looks
properly scoped — but it's actually scoping to the entire 647-chunk pool, not the
~135 chunks genuinely fetched for Q1.

**For Q2–Q5** (`QUESTION_ID = "q2"…"q5"`): the filter matches **zero** chunks
(nothing in the DB carries those tags), so retrieval falls through the entire
chain and lands on `where_filter = None` — a raw nearest-neighbor vector search
across **all 647 chunks from all 5 questions pooled together**, with no
question-scoping whatsoever. Confirmed directly from the saved retrieval outputs:

```
q1: used_filter = {"question_id": "q1", "source_type": "player"/"team"}   (filter "worked")
q2: used_filter = null   (fell through to no filter)
q3: used_filter = null
q4: used_filter = null
q5: used_filter = null
```

## Why some retrieved chunks still look correct

The embeddings themselves are fine — vector similarity search genuinely finds the
topically-closest chunk in the pooled set. If there's only one "Rahul Tewatia IPL
career" chunk in the entire 647-chunk pool, a Tewatia-related query will surface it
on similarity merit alone, with or without question scoping.

The `question_id` filter was meant to be a **safety net** guaranteeing that
retrieval stays within the material actually fetched for that specific question.
That safety net is completely dead. It only becomes *visible* as a failure when two
questions' source material is close enough in embedding space that the wrong
question's chunk can outrank the right one.

## Where it actually breaks: cross-contamination

- **Q2** (needs the "2025 Indian Premier League" season article for the
  RCB vs SRH match): instead retrieves two duplicated chunks from the
  **"2024 Indian Premier League"** season page — material that was fetched for Q4.
  The correctly-fetched 2025 season page exists in raw data
  (`data/raw/wikipedia/q2_pages.json`, status: success) but never surfaces in the
  top-5, because nothing scopes the search away from the more numerous/competitive
  2024-season chunks pooled in from Q4's fetch.
- **Q3 / Q5**: an identical Jos Buttler chunk (`q3_pages_1_77` / `q5_pages_1_77`,
  same text, different chunk_id prefix) appears in **both** questions' top-5 —
  direct evidence that retrieval is drawing from the same undifferentiated pool
  rather than each question's own fetched material.

## Net effect

This is a **silently-failing safety mechanism**, not an outright crash:
- It looks fine for Q1 (filter "matches" by accident).
- It looks fine for most of Q3/Q4/Q5 (vector similarity alone usually finds the
  right entity because there's only one strong candidate in the pool).
- It visibly fails for Q2, where topic overlap (2024 vs 2025 IPL season content)
  lets the wrong question's material win — producing a final answer built on the
  wrong season's evidence.

## Root cause

Hardcoded `"question_id": "q1"` string literals in the per-question Wikipedia fetch
scripts (`fetch_wikipedia.py` and its per-question copies), never parameterized or
updated when the scripts were duplicated for q2–q5.

## Fix scope

Every per-question fetch code path that writes `fetched_pages.append({...})` needs
its `"question_id"` value corrected to match the question it's actually fetching
for, followed by a full re-run of chunk → embed → retrieve for the affected
questions so the vector store metadata reflects the corrected tags.

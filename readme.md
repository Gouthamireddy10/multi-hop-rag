All the runnable files are in /src

# Multi-Hop RAG over IPL Cricket Data

A multi-hop Retrieval-Augmented Generation system that answers analytical
questions about the Indian Premier League by combining **structured data**
(ball-by-ball Cricsheet match data + a derived "pressure index") with
**unstructured data** (Wikipedia article chunks retrieved via a vector store),
and synthesizing both through an LLM (Groq).

The system answers 5 questions (`q1`–`q5`), each following the same hop chain:

```
Cricsheet match data
      |
      v
Pressure index (derived metric)
      |
      v
Structured answer for the question  ----->  Wikipedia search queries
                                                   |
                                                   v
                                          Wikipedia pages -> chunks -> embeddings
                                                   |
                                                   v
                                          Retrieved chunks (vector search + MMR)
                                                   |
                                                   v
                                  Final answer (LLM grounded in both structured
                                       data and retrieved Wikipedia evidence)
```

---

## 1. Setup

### 1.1 Clone and create a virtual environment

```bash
git clone https://github.com/Gouthamireddy10/multi-hop-rag.git
cd multi-hop-rag

python -m venv myenv

# Windows
myenv\Scripts\activate
# macOS / Linux
source myenv/bin/activate

pip install -r requirements.txt
```

### 1.2 Configure environment variables

Create a `.env` file in the project root (it's git-ignored, so this stays local):

```
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=llama-3.3-70b-versatile
GROQ_MAX_TOKENS=2048
GROQ_TEMPERATURE=0.1
```

Get a free API key from [console.groq.com](https://console.groq.com).

> **Note on rate limits:** the `on_demand` tier for `llama-3.3-70b-versatile`
> caps requests at 12,000 tokens **per request** (not cumulative). The
> generation step (`final_generation.py`) already trims its prompts to stay
> under this limit.

---

## 2. Repository contents

The repo ships with all intermediate data already generated, so you can
inspect every stage's output (`outputs/`, `data/processed/`,
`data/raw/wikipedia/`, `data/vector_store/chroma_db/`) without running
anything. If you want to regenerate everything from scratch — or rerun a
single stage — follow the pipeline below.

Key directories:

| Path | Contents |
|---|---|
| `data/raw/cricsheet/` | Raw Cricsheet ball-by-ball match CSVs (seasons 2024–2026) |
| `data/raw/wikipedia/` | Fetched Wikipedia pages per question (`q{N}_pages.json`) |
| `data/processed/` | Processed match data, pressure-index CSVs, Wikipedia chunks |
| `data/vector_store/chroma_db/` | Chroma vector store (embedded Wikipedia chunks) |
| `outputs/retrieval_inputs/` | Structured answers per question (`q{N}_structured_output.json`) |
| `outputs/generated_queries/` | LLM-generated Wikipedia search queries per question |
| `outputs/retrieved_chunks/` | Top-k retrieved chunks per question |
| `outputs/final_answers/` | Final LLM-generated answers per question |
| `outputs/evaluation/` | Manual relevance labels + precision@k results |
| `outputs/plots/` | Generated plots (e.g. Q4's player pressure-index arc) |
| `src/` | Pipeline source code |

---

## 3. Running the pipeline end to end

The pipeline has a fan-out → aggregate → fan-in shape. Steps 3.1–3.2 run once
globally; 3.3–3.5 run once **per question** (`q1`–`q5`); 3.6–3.7 are global
aggregation steps that must run *after* every question's Wikipedia pages have
been fetched; 3.8–3.9 run once per question again.

> Several scripts (`fetch_wikipedia.py`, `groq_query_generator.py`,
> `query_retrieval.py`, `src/generation/final_generation.py`) select the
> question via a hard-coded `QUESTION_ID = "qN"` constant near the top of the
> file. Edit that constant to `"q1"`, `"q2"`, … `"q5"` and rerun the script for
> each question.

### 3.1 Process raw match data

```bash
python -m src.process_cricsheet
```
Combines the raw per-match CSVs in `data/raw/cricsheet/` into
`data/processed/deliveries_all_seasons.csv`.

### 3.2 Compute the pressure index

```bash
python -m src.pressure_index
```
Derives a per-delivery "pressure index" metric and writes
`data/processed/deliveries_with_pressure_index.csv` (used as the structured
data source for every question).

### 3.3 Generate the structured answer for a question

```bash
python -m src.q1_fetch_structured_data   # repeat with q2 ... q5
```
Each `q{N}_fetch_structured_data.py` answers its question directly from the
structured cricket data and writes `outputs/retrieval_inputs/q{N}_structured_output.json`
(Q4 additionally saves a plot to `outputs/plots/`).

### 3.4 Generate Wikipedia search queries

In `src/generation/groq_query_generator.py`, set `QUESTION_ID = "q1"` (then
`"q2"`, …), then run:

```bash
python -m src.generation.groq_query_generator
```
Reads that question's structured answer and asks the LLM to produce targeted
Wikipedia search queries, saved to `outputs/generated_queries/q{N}_wikipedia_queries.json`.

### 3.5 Fetch Wikipedia pages

In `src/fetch_wikipedia.py`, set `QUESTION_ID = "q1"` (then `"q2"`, …), then run:

```bash
python -m src.fetch_wikipedia
```
Resolves and downloads the relevant Wikipedia articles, tagging every page
with its `question_id`, and saves them to `data/raw/wikipedia/q{N}_pages.json`.

**Repeat steps 3.3–3.5 for every question (`q1`–`q5`)** before continuing —
the next two steps aggregate across all of them.

### 3.6 Chunk all fetched Wikipedia pages (global)

```bash
python -m src.chunk_wikipedia
```
Globs every `*_pages.json` file in `data/raw/wikipedia/`, splits each page
into chunks (carrying forward its `question_id`), and combines everything into
`data/processed/wikipedia_chunks/all_wikipedia_chunks.json`.

### 3.7 Build the vector store (global)

```bash
python -m src.embeddings
```
Embeds every chunk in `all_wikipedia_chunks.json` and rebuilds the Chroma
collection at `data/vector_store/chroma_db/` from scratch.

### 3.8 Retrieve chunks for a question

In `src/query_retrieval.py`, set `QUESTION_ID = "q1"` (then `"q2"`, …), then run:

```bash
python -m src.query_retrieval
```
Runs vector search scoped to that question's chunks, then re-ranks the
candidate pool with **Maximal Marginal Relevance (MMR, λ=0.6)** to balance
relevance against redundancy, saving the final top-5 chunks to
`outputs/retrieved_chunks/q{N}_top_5_chunks.json`.

### 3.9 Generate the final answer

In `src/generation/final_generation.py`, set `QUESTION_ID = "q1"` (then
`"q2"`, …), then run:

```bash
python -m src.generation.final_generation
```
Combines the structured answer (3.3) and retrieved Wikipedia evidence (3.8)
into a single grounded prompt, sends it to the Groq LLM, and saves the result
to `outputs/final_answers/q{N}_final_answer.json`.

---

## 4. Evaluation

```bash
python -m src.eval
```

Computes **strict** (label == 1 only) and **soft** (weighted average of
1.0 / 0.5 / 0.0 relevance labels) precision@k for the retrieved chunks of each
question, using the manually-labeled relevance judgments in
`outputs/evaluation/q{N}_retrieval_labels.json`. Results are written to
`outputs/evaluation/precision_summary.json`.

`outputs/evaluation/before_fix_precision_summary.json` and
`after_fix_precision_summary.json` capture a before/after comparison across a
retrieval bug fix (see `mismatch_bug_analysis.md` for the write-up).

---

## 5. Notes

- `mismatch_bug_analysis.md` documents a `question_id`-tagging bug discovered
  during development (chunks from one question's pool leaking into another's
  retrieval results) and how it was diagnosed and fixed.
- The vector store and all intermediate JSON/CSV outputs are committed to the
  repo, so you can explore results immediately without rerunning the pipeline.
- `myenv/` (the local virtual environment) is git-ignored — recreate it with
  `pip install -r requirements.txt` as shown in section 1.1.

import os
import json
from pathlib import Path
from typing import Dict, Any
from groq import Groq
from dotenv import load_dotenv


load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

MODEL_NAME = "llama-3.3-70b-versatile"


def get_groq_client() -> Groq:
    if not GROQ_API_KEY:
        raise ValueError(
            "Groq API key not found. Add GROQ_API_KEY to your .env file."
        )

    return Groq(api_key=GROQ_API_KEY)





query = {
    "one" : """Which IPL team has been most dependent on a single bowler in death overs across your
3 chosen seasons, and what does that bowler's Wikipedia page reveal about how they
developed as a death-over specialist?""",

    "two" : """Find the match where momentum shifted most dramatically according to your pressure
index. What does the Wikipedia season article say about that match and does it align
with what your index found?""",

    "three" : "Which batsman performs most differently when your pressure index is in the top 10% versus the bottom 10% of its distribution?",

    "four" : """Find a player whose pressure index scores show a clear dip followed by a recovery arc
across a single season. Plot that arc, identify the match where the dip began, and find
what the Wikipedia season article says about that match.""",

    "five" : """Build a pressure-proof opening pair from your 3 seasons using your pressure index.
Justify each selection with at least 2 data points per player one from Cricsheet stats, one
from their Wikipedia page."""
}



# Change these per question
QUESTION_ID = "q2"

STRUCTURED_JSON = Path(f"outputs/retrieval_inputs/{QUESTION_ID}_structured_output.json")
RETRIEVED_CHUNKS_JSON = Path(f"outputs/retrieved_chunks/{QUESTION_ID}_top_5_chunks.json")
OUTPUT_JSON = Path(f"outputs/final_answers/{QUESTION_ID}_final_answer.json")


GENERAL_SYSTEM_PROMPT = """
You are a careful IPL data science RAG assistant.

You must answer only using the provided context:
1. Structured Cricsheet evidence.
2. Retrieved Wikipedia chunks.

Do not use outside knowledge.
Do not invent facts.
Do not assume missing information.
Do not overstate weak evidence.

If the provided context is not sufficient to answer the question, say:
"Sufficient context is not available to answer this completely."

When answering:
- Use structured Cricsheet evidence for statistical or match-based claims.
- Use Wikipedia chunks only for background, career, player, team, or season context.
- Clearly separate what comes from structured data and what comes from Wikipedia.
- If Wikipedia evidence is indirect, say that it is indirect.
- Include confidence: High, Medium, or Low.
- Briefly explain why that confidence level was chosen.
- Include a short retrieval trace.
""".strip()



def load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


TOP_LEVEL_LIST_CAP = 3
NESTED_LIST_CAP = 1


def _cap_lists(value, in_nested_list=False):
    """
    Recursively caps list lengths inside the structured payload.

    q2 and q5's structured outputs carry top_candidate_matches /
    top_candidate_openers, where each ranked candidate embeds its own
    raw ball-by-ball sample list (context_deliveries / high_pressure_examples,
    up to 13 records each). That nesting is what blew prompts past Groq's
    per-request token limit (16.7K/15.3K vs a 12K cap), not the candidate
    counts themselves.

    All these lists are pre-sorted by rank/score, so keeping the first N
    keeps the most relevant entries. Top-level ranking/comparison lists
    (reachable without passing through another list) get a more generous
    cap than lists nested inside individual candidates - the latter are
    illustrative samples, not the analytical evidence the question needs.
    """
    if isinstance(value, dict):
        return {key: _cap_lists(item, in_nested_list) for key, item in value.items()}

    if isinstance(value, list):
        cap = NESTED_LIST_CAP if in_nested_list else TOP_LEVEL_LIST_CAP
        return [_cap_lists(item, in_nested_list=True) for item in value[:cap]]

    return value


def format_structured_evidence(structured_data: Dict[str, Any]) -> str:
    """
    General formatter.
    It does not assume Q1-specific fields - it passes through every field
    present in the structured payload (minus empty ones), so question-specific
    evidence keys (e.g. top_match, top_batter, top_arc, selected_opening_pair,
    top_candidate_*, candidates, retrieval_hint) survive regardless of which
    question produced the JSON. The previous version allowlisted only
    Q1-shaped keys (candidates/results/summary), which silently dropped the
    actual evidence for Q2-Q5 and left the LLM with nothing but metadata.

    Long candidate/example lists are capped (see _cap_lists) so the prompt
    stays within Groq's per-request token limit - the singular "top_X" /
    "selected_X" fields that hold the actual answer evidence are always
    passed through untouched.
    """

    compact_data = {
        key: _cap_lists(value)
        for key, value in structured_data.items()
        if value is not None
    }

    return json.dumps(compact_data, indent=2, ensure_ascii=False)


def format_retrieved_chunks(retrieved_data: Dict[str, Any]) -> str:
    chunks = retrieved_data.get("final_chunks", [])

    if not chunks:
        return "No Wikipedia chunks retrieved."

    formatted_chunks = []

    for i, chunk in enumerate(chunks, start=1):
        metadata = chunk.get("metadata", {})

        formatted_chunks.append(
            f"""
Chunk {i}
Chunk ID: {chunk.get("chunk_id")}
Wikipedia title: {metadata.get("wikipedia_title")}
Source type: {metadata.get("source_type")}
Target entity: {metadata.get("target_entity")}
URL: {metadata.get("wikipedia_url")}
Triggered by query: {chunk.get("triggered_by_query")}
Vector similarity: {chunk.get("vector_similarity")}
Keyword score: {chunk.get("keyword_score")}
Final retrieval score: {chunk.get("final_score")}

Text:
{chunk.get("text")}
""".strip()
        )

    return "\n\n---\n\n".join(formatted_chunks)


def build_general_final_prompt(
    original_question: str,
    structured_evidence: str,
    wikipedia_context: str
) -> str:
    return f"""
Original question:
{original_question}

Structured Cricsheet evidence:
{structured_evidence}

Retrieved Wikipedia context:
{wikipedia_context}

Task:
Answer the original question using only the provided structured evidence and Wikipedia context.

Output format:

Final Answer:
Write the answer directly. Use numbers from structured evidence where relevant. Use Wikipedia context only if it supports the explanation.

Structured Evidence Used:
Mention the key structured data points used.

Wikipedia Evidence Used:
Mention the key Wikipedia chunks/facts used. If the Wikipedia context is weak or only indirect, say so.

Confidence:
High / Medium / Low, with one short reason.

Retrieval Trace:
Briefly mention:
- what structured evidence was used
- which Wikipedia chunks were used
- whether the retrieved evidence was sufficient
""".strip()


def generate_final_answer(
    structured_data: Dict[str, Any],
    retrieved_data: Dict[str, Any]
) -> Dict[str, Any]:

    client = get_groq_client()

    original_question = (
        structured_data.get("question")
        or retrieved_data.get("original_question")
        or "Original question not found."
    )

    structured_evidence = format_structured_evidence(structured_data)
    wikipedia_context = format_retrieved_chunks(retrieved_data)

    user_prompt = build_general_final_prompt(
        original_question=original_question,
        structured_evidence=structured_evidence,
        wikipedia_context=wikipedia_context
    )

    response = client.chat.completions.create(
        model=MODEL_NAME,
        temperature=0.1,
        max_tokens=1400,
        messages=[
            {
                "role": "system",
                "content": GENERAL_SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ]
    )

    final_answer = response.choices[0].message.content

    return {
        "question_id": structured_data.get("question_id", QUESTION_ID),
        "model": MODEL_NAME,
        "original_question": original_question,
        "final_answer": final_answer,
        "inputs": {
            "structured_json": str(STRUCTURED_JSON),
            "retrieved_chunks_json": str(RETRIEVED_CHUNKS_JSON)
        },
        "retrieved_chunks": retrieved_data.get("final_chunks", [])
    }


def main():
    structured_data = load_json(STRUCTURED_JSON)
    retrieved_data = load_json(RETRIEVED_CHUNKS_JSON)

    result = generate_final_answer(
        structured_data=structured_data,
        retrieved_data=retrieved_data
    )

    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"Saved final answer to: {OUTPUT_JSON}")
    print("\nFinal answer:\n")
    print(result["final_answer"])


if __name__ == "__main__":
    main()
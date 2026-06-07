import os
import json
import re
from pathlib import Path
from typing import Any, Dict, List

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

def extract_json_from_llm_response(text: str) -> Dict[str, Any]:
    """
    Tries to safely extract JSON even if the LLM adds extra text.
    """
    text = text.strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", text, re.DOTALL)

    if not match:
        raise ValueError(f"No JSON object found in LLM response:\n{text}")

    return json.loads(match.group(0))


def detect_entities_from_structured_result(
    structured_result: Dict[str, Any]
) -> Dict[str, List[str]]:
    """
    General entity detector for all 5 IPL RAG questions.
    Detects players, teams/franchises, seasons/years, matches, and venues.
    """

    players = set()
    teams = set()
    years = set()
    matches = set()
    venues = set()

    def add_if_present(container, value):
        if value is not None and str(value).strip():
            container.add(str(value).strip())

    def scan_record(record: Dict[str, Any]):
        target_entity = record.get("target_entity")
        target_source_type = record.get("target_source_type")

        if target_entity:
            if target_source_type == "player":
                add_if_present(players, target_entity)
            elif target_source_type == "team":
                add_if_present(teams, target_entity)
            elif target_source_type == "season":
                add_if_present(years, target_entity)

        # Player-like fields
        for key in [
            "player", "bowler", "batter", "batsman",
            "non_striker", "player_name"
        ]:
            add_if_present(players, record.get(key))

        # Team-like fields
        for key in [
            "team", "batting_team", "bowling_team", "winner",
            "franchise", "opposition", "opponent",
            "team_1", "team_2"
        ]:
            add_if_present(teams, record.get(key))

        # Season/year-like fields
        for key in ["season", "year", "ipl_season"]:
            add_if_present(years, record.get(key))

        # Match-like fields
        for key in ["match_id", "match_title", "source_file"]:
            add_if_present(matches, record.get(key))

        # Venue
        add_if_present(venues, record.get("venue"))

        # Nested structured candidate
        nested = record.get("structured_candidate")
        if isinstance(nested, dict):
            scan_record(nested)

    # Scan candidates
    for candidate in structured_result.get("candidates", []):
        if isinstance(candidate, dict):
            scan_record(candidate)

    # Scan top_match for Q2
    top_match = structured_result.get("top_match")
    if isinstance(top_match, dict):
        scan_record(top_match)

    

    # Scan top_candidate_matches for Q2
    for match in structured_result.get("top_candidate_matches", []):
        if isinstance(match, dict):
            scan_record(match)

    # Scan top-level fields
    for key in ["season", "year", "ipl_season"]:
        add_if_present(years, structured_result.get(key))

    for season in structured_result.get("selected_seasons", []):
        add_if_present(years, season)

    # Scan wikipedia retrieval plan if available
    retrieval_hint = structured_result.get("retrieval_hint", {})
    if isinstance(retrieval_hint, dict):
        target_entity = retrieval_hint.get("preferred_page_title")
        target_source_type = retrieval_hint.get("target_source_type")

    return {
        "players": sorted(players),
        "teams": sorted(teams),
        "years": sorted(years),
        "matches": sorted(matches),
        "venues": sorted(venues),
    }

def compact_structured_result(structured_result: Dict[str, Any]) -> Dict[str, Any]:
    """
    Keeps only useful fields for query generation.
    This prevents Groq token-limit errors.
    Works generally for Q1-Q5.
    """

    compact = {}

    # Always keep question if present
    if structured_result.get("question"):
        compact["question"] = structured_result.get("question")

    # Keep selected seasons
    if structured_result.get("selected_seasons"):
        compact["selected_seasons"] = structured_result.get("selected_seasons")

    # Keep retrieval hint if available
    if isinstance(structured_result.get("retrieval_hint"), dict):
        compact["retrieval_hint"] = structured_result.get("retrieval_hint")

    # Compact candidates
    if isinstance(structured_result.get("candidates"), list):
        compact_candidates = []

        for candidate in structured_result["candidates"][:3]:
            if not isinstance(candidate, dict):
                continue

            metrics = candidate.get("structured_metrics", {})

            compact_candidate = {
                "rank": candidate.get("rank"),
                "player": (
                    candidate.get("player")
                    or candidate.get("bowler")
                    or candidate.get("batter")
                    or candidate.get("batsman")
                ),
                "team": (
                    candidate.get("team")
                    or candidate.get("bowling_team")
                    or candidate.get("batting_team")
                    or candidate.get("franchise")
                ),
                "season": candidate.get("season"),
                "match_id": candidate.get("match_id"),
                "match_title": candidate.get("match_title"),
                "venue": candidate.get("venue"),
                "key_metrics": {}
            }

            # Keep only a few important metrics, not everything
            useful_metric_keys = [
                "dependency_score",
                "death_ball_share",
                "death_wicket_share",
                "bowler_avg_pressure",
                "high_pressure_sr",
                "low_pressure_sr",
                "strike_rate_difference",
                "pressure_index",
                "momentum_shift_score",
                "avg_pressure",
                "pressure_score",
                "runs",
                "balls",
                "strike_rate",
            ]

            if isinstance(metrics, dict):
                for key in useful_metric_keys:
                    if key in metrics:
                        compact_candidate["key_metrics"][key] = metrics[key]

            compact_candidates.append(compact_candidate)

        compact["candidates"] = compact_candidates

    # Compact top_match for Q2
    if isinstance(structured_result.get("top_match"), dict):
        top_match = structured_result["top_match"]

        compact["top_match"] = {
            "season": top_match.get("season"),
            "match_id": top_match.get("match_id"),
            "match_title": top_match.get("match_title"),
            "team_1": top_match.get("team_1"),
            "team_2": top_match.get("team_2"),
            "venue": top_match.get("venue"),
            "date": top_match.get("date"),
            "winner": top_match.get("winner"),
            "momentum_shift_score": top_match.get("momentum_shift_score"),
            "pressure_index": top_match.get("pressure_index"),
        }

    # Compact candidate matches if present
    if isinstance(structured_result.get("top_candidate_matches"), list):
        compact["top_candidate_matches"] = []

        for match in structured_result["top_candidate_matches"][:3]:
            if not isinstance(match, dict):
                continue

            compact["top_candidate_matches"].append({
                "season": match.get("season"),
                "match_id": match.get("match_id"),
                "match_title": match.get("match_title"),
                "team_1": match.get("team_1"),
                "team_2": match.get("team_2"),
                "venue": match.get("venue"),
                "date": match.get("date"),
                "winner": match.get("winner"),
                "momentum_shift_score": match.get("momentum_shift_score"),
            })

    # Generic useful top-level fields
    for key in [
        "player",
        "bowler",
        "batter",
        "batsman",
        "team",
        "franchise",
        "season",
        "year",
        "match_id",
        "match_title",
        "venue",
        "winner",
    ]:
        if key in structured_result:
            compact[key] = structured_result[key]

    return compact

def build_query_generation_prompt(
    original_question: str,
    compact_structured_result_data: Dict[str, Any],
    detected_entities: Dict[str, List[str]],
    num_queries: int = 3
) -> str:
    """
    Builds a compact, generalized prompt for LLM query generation.
    """

    return f"""
You are generating search queries for a cricket multi-hop RAG system.

Generate exactly {num_queries} concise Wikipedia retrieval queries.

Original question:
{original_question}

Compact structured Cricsheet evidence:
{json.dumps(compact_structured_result_data, indent=2, ensure_ascii=False)}

Detected entities:
{json.dumps(detected_entities, indent=2, ensure_ascii=False)}

Rules:
1. Generate exactly {num_queries} queries.
2. Each query must be suitable for semantic search over chunked Wikipedia text.
3. Use entities from the structured evidence: player, team/franchise, season, match, venue.
4. If the question asks about a player's Wikipedia page, include at least one player-page query.
5. If the question asks about a team/franchise, include at least one team-page query.
6. If the question asks what a season article says, include at least one season-page query.
7. If a specific match is involved, include the season + both teams + match context.
8. Do not generate generic queries like "IPL cricket".
9. Prefer full/resolved names when available.
10. Keep each query short and specific.
11. Return only valid JSON. No markdown. No explanation.

Required JSON format:
{{
  "queries": [
    {{
      "query": "query text here",
      "target_source_type": "player | team | season",
      "target_entity": "entity/page this query should retrieve",
      "reason": "short reason why this query is useful"
    }}
  ]
}}
""".strip()

def generate_wikipedia_queries(
    original_question: str,
    structured_result: Dict[str, Any],
    num_queries: int = 3
) -> Dict[str, Any]:
    """
    Uses Groq LLM to generate Wikipedia retrieval queries.
    """

    client = get_groq_client()

    detected_entities = detect_entities_from_structured_result(structured_result)
    compact_result = compact_structured_result(structured_result)

    prompt = build_query_generation_prompt(
        original_question=original_question,
        compact_structured_result_data=compact_result,
        detected_entities=detected_entities,
        num_queries=num_queries
    )

    response = client.chat.completions.create(
        model=MODEL_NAME,
        temperature=0.2,
        max_tokens=700,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a precise query generator for a cricket RAG pipeline. "
                    "You must return only valid JSON."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    raw_text = response.choices[0].message.content
    parsed = extract_json_from_llm_response(raw_text)

    queries = parsed.get("queries", [])

    if len(queries) != num_queries:
        raise ValueError(
            f"Expected {num_queries} queries, got {len(queries)}. "
            f"LLM output:\n{raw_text}"
        )

    return {
        "original_question": original_question,
        "detected_entities": detected_entities,
        "generated_queries": queries,
        "model": MODEL_NAME
    }


def main():
    QUESTION_ID = "q5"

    structured_result_path = Path(f"outputs/retrieval_inputs/{QUESTION_ID}_structured_output.json")
    output_path = Path(f"outputs/generated_queries/{QUESTION_ID}_wikipedia_queries.json")

    with open(structured_result_path, "r", encoding="utf-8") as f:
        structured_result = json.load(f)

    original_question = structured_result.get("question")

    if not original_question:
        raise ValueError(f"No question field found in {structured_result_path}")

    result = generate_wikipedia_queries(
        original_question=original_question,
        structured_result=structured_result,
        num_queries=3
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"Saved generated queries to: {output_path}")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
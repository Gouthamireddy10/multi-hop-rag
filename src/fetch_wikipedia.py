import json
from pathlib import Path

import requests
import wikipediaapi


# Change this per question - it must match the question whose
# generated_queries file is being fetched below (drives the
# "question_id" tag stored on every fetched page/chunk).
QUESTION_ID = "q4"

INPUT_JSON = Path(f"outputs/generated_queries/{QUESTION_ID}_wikipedia_queries.json")
OUTPUT_JSON = Path(f"data/raw/wikipedia/{QUESTION_ID}_pages.json")
RESOLVED_TITLES_JSON = Path(f"data/raw/wikipedia/{QUESTION_ID}_resolved_titles.json")

WIKI_API_URL = "https://en.wikipedia.org/w/api.php"


PLAYER_TITLE_ALIASES = {
    "HH Pandya": "Hardik Pandya",
    "R Tewatia": "Rahul Tewatia",
    "RR Pant": "Rishabh Pant",
    "JJ Bumrah": "Jasprit Bumrah",
    "B Kumar": "Bhuvneshwar Kumar",
    "V Kohli": "Virat Kohli",
    "RG Sharma": "Rohit Sharma",
    "S Dhawan": "Shikhar Dhawan",
    "KL Rahul": "KL Rahul",
    "SV Samson": "Sanju Samson",
    "GJ Maxwell": "Glenn Maxwell",
    "F du Plessis": "Faf du Plessis",
    "JC Buttler": "Jos Buttler",
    "Shubman Gill": "Shubman Gill",
    "RD Gaikwad": "Ruturaj Gaikwad",
    "DA Warner": "David Warner",
    "SA Yadav": "Suryakumar Yadav",
    "N Pooran": "Nicholas Pooran",
    "AD Russell": "Andre Russell",
    "RA Jadeja": "Ravindra Jadeja",
    "MS Dhoni": "MS Dhoni",
    "Rashid Khan": "Rashid Khan (cricketer)",
    "YS Chahal": "Yuzvendra Chahal",
    "K Rabada": "Kagiso Rabada",
    "TA Boult": "Trent Boult",
    "Mohammed Shami": "Mohammed Shami",
    "Arshdeep Singh": "Arshdeep Singh",
    "HV Patel": "Harshal Patel",
    "Avesh Khan": "Avesh Khan",
    "T Natarajan": "T. Natarajan",
    "DJ Bravo": "Dwayne Bravo",
    "SP Narine": "Sunil Narine",
}

TEAM_TITLE_ALIASES = {
    "Mumbai Indians": "Mumbai Indians",
    "Punjab Kings": "Punjab Kings",
    "Royal Challengers Bengaluru": "Royal Challengers Bengaluru",
    "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
    "Chennai Super Kings": "Chennai Super Kings",
    "Kolkata Knight Riders": "Kolkata Knight Riders",
    "Rajasthan Royals": "Rajasthan Royals",
    "Delhi Capitals": "Delhi Capitals",
    "Sunrisers Hyderabad": "Sunrisers Hyderabad",
    "Gujarat Titans": "Gujarat Titans",
    "Lucknow Super Giants": "Lucknow Super Giants",
}


def get_wikipedia_client():
    return wikipediaapi.Wikipedia(
        language="en",
        user_agent="orange-invest-ipl-rag/1.0"
    )


def fetch_wikipedia_page(wiki, title):
    page = wiki.page(title)

    if not page.exists():
        return None

    return {
        "title": page.title,
        "url": page.fullurl,
        "summary": page.summary,
        "text": page.text
    }


def wikipedia_search(query, limit=5):
    params = {
        "action": "query",
        "list": "search",
        "srsearch": query,
        "format": "json",
        "srlimit": limit,
    }

    response = requests.get(WIKI_API_URL, params=params, timeout=20)
    response.raise_for_status()

    data = response.json()
    return data.get("query", {}).get("search", [])


def is_probably_valid_page(page_data, source_type):
    if page_data is None:
        return False

    text_to_check = (
        page_data.get("title", "") + " " +
        page_data.get("summary", "")[:1500] + " " +
        page_data.get("text", "")[:3000]
    ).lower()

    if source_type == "player":
        keywords = [
            "cricketer",
            "cricket",
            "bowler",
            "batsman",
            "batter",
            "indian premier league",
            "ipl",
            "t20",
            "wicket",
        ]

    elif source_type == "team":
        keywords = [
            "indian premier league",
            "ipl",
            "franchise",
            "cricket team",
            "twenty20",
            "t20",
        ]

    elif source_type == "season":
        keywords = [
            "indian premier league",
            "ipl",
            "season",
            "final",
            "points table",
            "playoffs",
        ]

    else:
        keywords = [
            "cricket",
            "indian premier league",
            "ipl",
        ]

    return any(keyword in text_to_check for keyword in keywords)


def get_alias_title(entity_name, source_type):
    if source_type == "player":
        return PLAYER_TITLE_ALIASES.get(entity_name)

    if source_type == "team":
        return TEAM_TITLE_ALIASES.get(entity_name)

    return None


def build_search_queries(entity_name, source_type, generated_query):
    if source_type == "player":
        return [
            f"{entity_name} cricketer",
            f"{entity_name} IPL",
            f"{entity_name} Indian Premier League",
            generated_query,
        ]

    if source_type == "team":
        return [
            f"{entity_name} Indian Premier League",
            f"{entity_name} IPL franchise",
            f"{entity_name} cricket team",
            generated_query,
        ]

    if source_type == "season":
        return [
            f"{entity_name} Indian Premier League",
            f"{entity_name} IPL season",
            generated_query,
        ]

    return [
        entity_name,
        generated_query,
    ]


def resolve_wikipedia_title(wiki, entity_name, source_type, generated_query):
    search_results_log = []

    # 1. Manual alias
    alias_title = get_alias_title(entity_name, source_type)

    if alias_title:
        page_data = fetch_wikipedia_page(wiki, alias_title)

        if is_probably_valid_page(page_data, source_type):
            return {
                "resolved_title": page_data["title"],
                "resolution_method": "manual_alias",
                "search_results": search_results_log,
            }

    # 2. Exact page title
    page_data = fetch_wikipedia_page(wiki, entity_name)

    if is_probably_valid_page(page_data, source_type):
        return {
            "resolved_title": page_data["title"],
            "resolution_method": "exact_title",
            "search_results": search_results_log,
        }

    # 3. Wikipedia search
    search_queries = build_search_queries(
        entity_name=entity_name,
        source_type=source_type,
        generated_query=generated_query,
    )

    for search_query in search_queries:
        results = wikipedia_search(search_query, limit=5)

        search_results_log.append({
            "query": search_query,
            "results": [
                {
                    "title": result.get("title"),
                    "snippet": result.get("snippet"),
                }
                for result in results
            ],
        })

        for result in results:
            candidate_title = result.get("title")
            candidate_page = fetch_wikipedia_page(wiki, candidate_title)

            if is_probably_valid_page(candidate_page, source_type):
                return {
                    "resolved_title": candidate_page["title"],
                    "resolution_method": f"wikipedia_search: {search_query}",
                    "search_results": search_results_log,
                }

    return {
        "resolved_title": None,
        "resolution_method": "not_found",
        "search_results": search_results_log,
    }


def main():
    wiki = get_wikipedia_client()

    with open(INPUT_JSON, "r", encoding="utf-8") as f:
        generated_query_data = json.load(f)

    original_question = generated_query_data["original_question"]
    generated_queries = generated_query_data["generated_queries"]
    detected_entities = generated_query_data.get("detected_entities", {})

    fetched_pages = []
    resolved_titles = {}

    for idx, query_item in enumerate(generated_queries, start=1):
        generated_query = query_item["query"]
        source_type = query_item["target_source_type"]
        target_entity = query_item["target_entity"]
        reason = query_item.get("reason", "")

        print("\n" + "-" * 80)
        print(f"Query #{idx}")
        print("Target entity:", target_entity)
        print("Source type:", source_type)
        print("Generated query:", generated_query)

        resolution = resolve_wikipedia_title(
            wiki=wiki,
            entity_name=target_entity,
            source_type=source_type,
            generated_query=generated_query,
        )

        resolved_title = resolution["resolved_title"]

        if resolved_title is None:
            print(f"Could not resolve Wikipedia page for: {target_entity}")

            fetched_pages.append({
                "question_id": QUESTION_ID,
                "original_question": original_question,
                "source_type": source_type,
                "target_entity": target_entity,
                "generated_query": generated_query,
                "reason": reason,
                "detected_entities": detected_entities,
                "wikipedia_page": None,
                "page_resolution": resolution,
                "status": "page_not_found",
            })

            continue

        page_data = fetch_wikipedia_page(wiki, resolved_title)

        if page_data is None:
            print(f"Resolved title found but page fetch failed: {resolved_title}")

            fetched_pages.append({
                "question_id": QUESTION_ID,
                "original_question": original_question,
                "source_type": source_type,
                "target_entity": target_entity,
                "generated_query": generated_query,
                "reason": reason,
                "detected_entities": detected_entities,
                "wikipedia_page": None,
                "page_resolution": resolution,
                "status": "page_fetch_failed",
            })

            continue

        resolved_titles[target_entity] = {
            "source_type": source_type,
            "resolved_title": resolved_title,
            "resolution_method": resolution["resolution_method"],
            "url": page_data["url"],
        }

        fetched_pages.append({
            "question_id": QUESTION_ID,
            "original_question": original_question,
            "source_type": source_type,
            "target_entity": target_entity,
            "generated_query": generated_query,
            "reason": reason,
            "detected_entities": detected_entities,
            "wikipedia_page": page_data,
            "page_resolution": resolution,
            "status": "success",
        })

        print(f"Resolved title: {resolved_title}")
        print(f"Resolution method: {resolution['resolution_method']}")
        print(f"Fetched page: {page_data['title']}")
        print(f"URL: {page_data['url']}")
        print(f"Text length: {len(page_data['text'])}")

    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(fetched_pages, f, indent=2, ensure_ascii=False)

    with open(RESOLVED_TITLES_JSON, "w", encoding="utf-8") as f:
        json.dump(resolved_titles, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 80)
    print(f"Saved {len(fetched_pages)} Wikipedia page records to {OUTPUT_JSON}")
    print(f"Saved resolved title mapping to {RESOLVED_TITLES_JSON}")


if __name__ == "__main__":
    main()
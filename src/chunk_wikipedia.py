# import json
# from pathlib import Path
# from langchain_text_splitters import RecursiveCharacterTextSplitter


# INPUT_DIR = Path("data/raw/wikipedia")
# OUTPUT_DIR = Path("data/processed/wikipedia_chunks")


# splitter = RecursiveCharacterTextSplitter(
#     chunk_size=800,
#     chunk_overlap=120,
#     separators=["\n\n", "\n", ". ", " ", ""]
# )


# def extract_page_text(record):
#     """
#     Handles JSON records like:
#     {
#         "wikipedia_page": {
#             "title": "...",
#             "url": "...",
#             "summary": "...",
#             "text": "..."
#         }
#     }
#     """

#     wikipedia_page = record.get("wikipedia_page", {})

#     title = wikipedia_page.get("title")
#     url = wikipedia_page.get("url")
#     text = wikipedia_page.get("text")

#     return title, url, text


# def chunk_single_pages_file(input_json_path: Path):
#     print(f"\nProcessing file: {input_json_path}")

#     with open(input_json_path, "r", encoding="utf-8") as f:
#         records = json.load(f)

#     all_chunks = []

#     for record_index, record in enumerate(records):
#         status = record.get("status", "success")

#         if status != "success":
#             print(f"Skipping failed record at index {record_index}")
#             continue

#         title, url, wikipedia_text = extract_page_text(record)

#         if not wikipedia_text:
#             print(f"No Wikipedia text found at index {record_index}")
#             continue

#         chunks = splitter.split_text(wikipedia_text)

#         for chunk_index, chunk_text in enumerate(chunks):
#             chunk_record = {
#                 "source_file": input_json_path.name,
#                 "question_id": record.get("question_id"),
#                 "source_type": record.get("source_type"),
#                 "entity_name": (
#                     record.get("bowler")
#                     or record.get("player")
#                     or record.get("team")
#                     or title
#                 ),
#                 "wikipedia_title": title,
#                 "wikipedia_url": url,
#                 "chunk_id": f"{input_json_path.stem}_{record_index}_{chunk_index}",
#                 "chunk_index": chunk_index,
#                 "text": chunk_text,
#                 "retrieval_queries": record.get("retrieval_queries", []),
#                 "structured_candidate": record.get("structured_candidate", {}),
#                 "page_resolution": record.get("page_resolution", {})
#             }

#             all_chunks.append(chunk_record)

#         print(f"Chunked page: {title} | chunks: {len(chunks)}")

#     return all_chunks


# def main():
#     OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

#     # Finds files ending with "pages.json"
#     # Example:
#     # q1_bowler_pages.json
#     # q2_match_pages.json
#     # q3_player_pages.json
#     input_files = sorted(INPUT_DIR.glob("*pages.json"))

#     if not input_files:
#         raise FileNotFoundError(
#             f"No files ending with 'pages.json' found in {INPUT_DIR}"
#         )

#     combined_chunks = []

#     for input_json_path in input_files:
#         chunks = chunk_single_pages_file(input_json_path)

#         output_file = OUTPUT_DIR / input_json_path.name.replace(
#             "pages.json",
#             "chunks.json"
#         )

#         with open(output_file, "w", encoding="utf-8") as f:
#             json.dump(chunks, f, indent=2, ensure_ascii=False)

#         print(f"Saved {len(chunks)} chunks to {output_file}")

#         combined_chunks.extend(chunks)

#     combined_output_file = OUTPUT_DIR / "all_wikipedia_chunks.json"

#     with open(combined_output_file, "w", encoding="utf-8") as f:
#         json.dump(combined_chunks, f, indent=2, ensure_ascii=False)

#     print(f"\nSaved combined chunks to {combined_output_file}")
#     print(f"Total chunks: {len(combined_chunks)}")


# if __name__ == "__main__":
#     main()



import json
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter


INPUT_DIR = Path("data/raw/wikipedia")
OUTPUT_DIR = Path("data/processed/wikipedia_chunks")


splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=120,
    separators=["\n\n", "\n", ". ", " ", ""]
)


def extract_page_text(record):
    """
    Handles records like:

    {
        "question_id": "q1",
        "source_type": "player",
        "target_entity": "JJ Bumrah",
        "generated_query": "JJ Bumrah death overs bowling strategy",
        "wikipedia_page": {
            "title": "Jasprit Bumrah",
            "url": "https://en.wikipedia.org/wiki/Jasprit_Bumrah",
            "summary": "...",
            "text": "..."
        },
        "status": "success"
    }
    """

    wikipedia_page = record.get("wikipedia_page") or {}

    title = wikipedia_page.get("title")
    url = wikipedia_page.get("url")
    text = wikipedia_page.get("text")

    return title, url, text


def chunk_single_pages_file(input_json_path: Path):
    print(f"\nProcessing file: {input_json_path}")

    with open(input_json_path, "r", encoding="utf-8") as f:
        records = json.load(f)

    if not isinstance(records, list):
        raise ValueError(
            f"Expected a list of page records in {input_json_path}, "
            f"but got {type(records)}"
        )

    all_chunks = []

    for record_index, record in enumerate(records):
        status = record.get("status", "success")

        if status != "success":
            print(f"Skipping failed record at index {record_index} | status={status}")
            continue

        title, url, wikipedia_text = extract_page_text(record)

        if not wikipedia_text:
            print(f"No Wikipedia text found at index {record_index}")
            continue

        chunks = splitter.split_text(wikipedia_text)

        for chunk_index, chunk_text in enumerate(chunks):
            chunk_record = {
                # File metadata
                "source_file": input_json_path.name,
                "question_id": record.get("question_id"),

                # Question/query metadata
                "original_question": record.get("original_question"),
                "generated_query": record.get("generated_query"),
                "reason": record.get("reason"),

                # Entity metadata
                "source_type": record.get("source_type"),
                "target_entity": record.get("target_entity"),
                "detected_entities": record.get("detected_entities", {}),

                # Wikipedia metadata
                "wikipedia_title": title,
                "wikipedia_url": url,
                "page_resolution": record.get("page_resolution", {}),

                # Chunk metadata
                "chunk_id": f"{input_json_path.stem}_{record_index}_{chunk_index}",
                "chunk_index": chunk_index,
                "text": chunk_text,
            }

            all_chunks.append(chunk_record)

        print(
            f"Chunked page: {title} | "
            f"entity: {record.get('target_entity')} | "
            f"chunks: {len(chunks)}"
        )

    return all_chunks


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # This will catch:
    # q1_pages.json
    # q2_pages.json
    # q3_pages.json
    # q4_pages.json
    # q5_pages.json
    #
    # It will also catch:
    # q1_bowler_pages.json
    # q2_match_pages.json
    input_files = sorted(INPUT_DIR.glob("*pages.json"))

    if not input_files:
        raise FileNotFoundError(
            f"No files ending with 'pages.json' found in {INPUT_DIR}"
        )

    combined_chunks = []

    for input_json_path in input_files:
        chunks = chunk_single_pages_file(input_json_path)

        output_file = OUTPUT_DIR / input_json_path.name.replace(
            "pages.json",
            "chunks.json"
        )

        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(chunks, f, indent=2, ensure_ascii=False)

        print(f"Saved {len(chunks)} chunks to {output_file}")

        combined_chunks.extend(chunks)

    combined_output_file = OUTPUT_DIR / "all_wikipedia_chunks.json"

    with open(combined_output_file, "w", encoding="utf-8") as f:
        json.dump(combined_chunks, f, indent=2, ensure_ascii=False)

    print(f"\nSaved combined chunks to {combined_output_file}")
    print(f"Total chunks: {len(combined_chunks)}")


if __name__ == "__main__":
    main()
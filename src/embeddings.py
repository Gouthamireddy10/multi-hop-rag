# from pathlib import Path
# import json
# import chromadb
# from sentence_transformers import SentenceTransformer


# CHUNKS_JSON = Path("data/processed/wikipedia_chunks/q1_bowler_chunks.json")
# CHROMA_DIR = Path("data/vector_store/chroma_db")
# COLLECTION_NAME = "ipl_wikipedia_chunks"

# CHROMA_DIR.mkdir(parents=True, exist_ok=True)


# def build_metadata(chunk):
#     structured_candidate = chunk.get("structured_candidate", {})
#     structured_metrics = structured_candidate.get("structured_metrics", {})
#     page_resolution = chunk.get("page_resolution", {})

#     return {
#         "question_id": chunk.get("question_id", ""),
#         "source_type": chunk.get("source_type", ""),
#         "entity_name": chunk.get("entity_name", ""),
#         "wikipedia_title": chunk.get("wikipedia_title", ""),
#         "wikipedia_url": chunk.get("wikipedia_url", ""),
#         "chunk_index": int(chunk.get("chunk_index", -1)),

#     }


# def main():
#     with open(CHUNKS_JSON, "r", encoding="utf-8") as f:
#         chunks = json.load(f)

#     if not chunks:
#         raise ValueError("No chunks found in input JSON.")

#     ids = []
#     documents = []
#     metadatas = []

#     for chunk in chunks:
#         text = chunk.get("text", "").strip()

#         if not text:
#             continue

#         ids.append(chunk["chunk_id"])
#         documents.append(text)
#         metadatas.append(build_metadata(chunk))

#     print(f"Loaded {len(documents)} non-empty chunks.")

#     model = SentenceTransformer("all-MiniLM-L6-v2")

#     embeddings = model.encode(
#         documents,
#         batch_size=32,
#         show_progress_bar=True,
#         normalize_embeddings=True
#     ).tolist()

#     client = chromadb.PersistentClient(path=str(CHROMA_DIR))

#     collection = client.get_or_create_collection(
#         name=COLLECTION_NAME,
#         metadata={"hnsw:space": "cosine"}
#     )

#     collection.add(
#         ids=ids,
#         documents=documents,
#         embeddings=embeddings,
#         metadatas=metadatas
#     )

#     print(f"Stored {len(documents)} chunks in ChromaDB.")
#     print(f"Collection: {COLLECTION_NAME}")
#     print(f"Path: {CHROMA_DIR}")


# if __name__ == "__main__":
#     main()





from pathlib import Path
import json
import chromadb
from sentence_transformers import SentenceTransformer


CHUNKS_JSON = Path("data/processed/wikipedia_chunks/all_wikipedia_chunks.json")
CHROMA_DIR = Path("data/vector_store/chroma_db")
COLLECTION_NAME = "ipl_wikipedia_chunks"

CHROMA_DIR.mkdir(parents=True, exist_ok=True)


def build_metadata(chunk):
    page_resolution = chunk.get("page_resolution", {})

    # Chroma metadata should contain only simple values:
    # str, int, float, bool, or None.
    return {
        "source_file": chunk.get("source_file", ""),
        "question_id": chunk.get("question_id", ""),
        "source_type": chunk.get("source_type", ""),
        "target_entity": chunk.get("target_entity", ""),
        "wikipedia_title": chunk.get("wikipedia_title", ""),
        "wikipedia_url": chunk.get("wikipedia_url", ""),
        "chunk_index": int(chunk.get("chunk_index", -1)),
        "generated_query": chunk.get("generated_query", ""),
        "reason": chunk.get("reason", ""),
        "resolved_title": page_resolution.get("resolved_title", ""),
        "resolution_method": page_resolution.get("resolution_method", ""),
    }


def load_chunks(chunks_json):
    with open(chunks_json, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    if not chunks:
        raise ValueError(f"No chunks found in input JSON: {chunks_json}")

    ids = []
    documents = []
    metadatas = []

    seen_ids = set()

    for chunk in chunks:
        text = chunk.get("text", "").strip()
        chunk_id = chunk.get("chunk_id")

        if not text:
            continue

        if not chunk_id:
            continue

        # Avoid duplicate IDs inside Chroma
        if chunk_id in seen_ids:
            continue

        seen_ids.add(chunk_id)

        ids.append(chunk_id)
        documents.append(text)
        metadatas.append(build_metadata(chunk))

    return ids, documents, metadatas


def main():
    ids, documents, metadatas = load_chunks(CHUNKS_JSON)

    print(f"Loaded {len(documents)} non-empty unique chunks.")

    model = SentenceTransformer("all-MiniLM-L6-v2")

    embeddings = model.encode(
        documents,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True
    ).tolist()

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    # If collection already exists and you want a fresh rebuild, delete it first.
    existing_collections = [col.name for col in client.list_collections()]

    if COLLECTION_NAME in existing_collections:
        print(f"Deleting existing collection: {COLLECTION_NAME}")
        client.delete_collection(name=COLLECTION_NAME)

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    collection.add(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas
    )

    print(f"Stored {len(documents)} chunks in ChromaDB.")
    print(f"Collection: {COLLECTION_NAME}")
    print(f"Path: {CHROMA_DIR}")


if __name__ == "__main__":
    main()
# from pathlib import Path
# import json
# import chromadb
# from sentence_transformers import SentenceTransformer


# GENERATED_QUERIES_JSON = Path("outputs/generated_queries/q5_wikipedia_queries.json")
# OUTPUT_JSON = Path("outputs/retrieved_chunks/q5_top_5_chunks.json")

# CHROMA_DIR = Path("data/vector_store/chroma_db")
# COLLECTION_NAME = "ipl_wikipedia_chunks"

# QUESTION_ID = "q5"
# N_RESULTS_PER_QUERY = 5
# FINAL_TOP_K = 5


# RERANK_KEYWORDS = [
#     "death",
#     "death overs",
#     "yorker",
#     "slower ball",
#     "variation",
#     "bowling style",
#     "fast bowler",
#     "indian premier league",
#     "ipl",
#     "opening",
#     "pressure game",
#     "power play",
#     "batsman",
#     "left hand",
#     "right hand",
# ]


# def load_generated_queries(path):
#     with open(path, "r", encoding="utf-8") as f:
#         data = json.load(f)

#     generated_queries = data.get("generated_queries", [])

#     if not generated_queries:
#         raise ValueError(f"No generated queries found in: {path}")

#     return generated_queries


# def keyword_score(text, keywords):
#     text_lower = text.lower()

#     score = 0
#     matched_keywords = []

#     for keyword in keywords:
#         if keyword.lower() in text_lower:
#             score += 1
#             matched_keywords.append(keyword)

#     return score, matched_keywords


# def deduplicate_chunks(chunks):
#     unique = {}

#     for chunk in chunks:
#         chunk_id = chunk["chunk_id"]

#         # If same chunk appears multiple times, keep the better one.
#         if chunk_id not in unique:
#             unique[chunk_id] = chunk
#         else:
#             if chunk["vector_similarity"] > unique[chunk_id]["vector_similarity"]:
#                 unique[chunk_id] = chunk

#     return list(unique.values())


# def main():
#     generated_queries = load_generated_queries(GENERATED_QUERIES_JSON)

#     client = chromadb.PersistentClient(path=str(CHROMA_DIR))
#     collection = client.get_collection(COLLECTION_NAME)

#     model = SentenceTransformer("all-MiniLM-L6-v2")

#     all_retrieved_chunks = []

#     for query_item in generated_queries:
#         query_text = query_item["query"]
#         target_source_type = query_item.get("target_source_type")

#         print(f"\nRunning query: {query_text}")
#         print(f"Target source type: {target_source_type}")

#         query_embedding = model.encode(
#             query_text,
#             normalize_embeddings=True
#         ).tolist()

#         # Base filter: only Q1 chunks
#         where_filter = {
#             "$and": [
#                 {"question_id": {"$eq": QUESTION_ID}}
#             ]
#         }

#         # Optional filter by source_type if LLM provided it.
#         if target_source_type in ["player", "team", "season"]:
#             where_filter["$and"].append(
#                 {"source_type": {"$eq": target_source_type}}
#             )

#         results = collection.query(
#             query_embeddings=[query_embedding],
#             n_results=N_RESULTS_PER_QUERY,
#             where=where_filter
#         )

#         documents = results["documents"][0]
#         metadatas = results["metadatas"][0]
#         distances = results["distances"][0]
#         ids = results["ids"][0]

#         for chunk_id, doc, metadata, distance in zip(ids, documents, metadatas, distances):
#             # Chroma cosine distance: lower is better.
#             vector_similarity = 1 - distance

#             k_score, matched_keywords = keyword_score(doc, RERANK_KEYWORDS)

#             # Simple hybrid rerank score.
#             # You can tune 0.08 later.
#             final_score = vector_similarity + (0.08 * k_score)

#             all_retrieved_chunks.append({
#                 "chunk_id": chunk_id,
#                 "text": doc,
#                 "metadata": metadata,
#                 "triggered_by_query": query_text,
#                 "target_source_type": target_source_type,
#                 "distance": float(distance),
#                 "vector_similarity": float(vector_similarity),
#                 "keyword_score": int(k_score),
#                 "matched_keywords": matched_keywords,
#                 "final_score": float(final_score),
#             })

#     deduped_chunks = deduplicate_chunks(all_retrieved_chunks)

#     reranked_chunks = sorted(
#         deduped_chunks,
#         key=lambda x: x["final_score"],
#         reverse=True
#     )

#     final_chunks = reranked_chunks[:FINAL_TOP_K]

#     output_payload = {
#         "question_id": QUESTION_ID,
#         "generated_queries_file": str(GENERATED_QUERIES_JSON),
#         "retrieval_method": {
#             "filter": f"question_id == {QUESTION_ID}",
#             "n_results_per_query": N_RESULTS_PER_QUERY,
#             "deduplication": "chunk_id",
#             "reranking": "vector_similarity + 0.08 * keyword_score",
#             "final_top_k": FINAL_TOP_K,
#         },
#         "final_chunks": final_chunks,
#     }

#     OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)

#     with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
#         json.dump(output_payload, f, indent=2, ensure_ascii=False)

#     print(f"\nSaved final top {FINAL_TOP_K} chunks to: {OUTPUT_JSON}")

#     for i, chunk in enumerate(final_chunks, start=1):
#         print("\n" + "=" * 80)
#         print(f"Rank: {i}")
#         print(f"Chunk ID: {chunk['chunk_id']}")
#         print(f"Title: {chunk['metadata'].get('wikipedia_title')}")
#         print(f"Source type: {chunk['metadata'].get('source_type')}")
#         print(f"Triggered by: {chunk['triggered_by_query']}")
#         print(f"Vector similarity: {chunk['vector_similarity']:.4f}")
#         print(f"Keyword score: {chunk['keyword_score']}")
#         print(f"Final score: {chunk['final_score']:.4f}")
#         print(f"Matched keywords: {chunk['matched_keywords']}")
#         print("Text:")
#         print(chunk["text"][:700])


# if __name__ == "__main__":
#     main()




from pathlib import Path
import json
import chromadb
from sentence_transformers import SentenceTransformer


GENERATED_QUERIES_JSON = Path("outputs/generated_queries/q5_wikipedia_queries.json")
OUTPUT_JSON = Path("outputs/retrieved_chunks/q5_top_5_chunks.json")

CHROMA_DIR = Path("data/vector_store/chroma_db")
COLLECTION_NAME = "ipl_wikipedia_chunks"

QUESTION_ID = "q5"
N_RESULTS_PER_QUERY = 5
FINAL_TOP_K = 5

# MMR (Maximal Marginal Relevance) balances relevance against redundancy when
# picking the final top-k from the candidate pool:
#   mmr_score = MMR_LAMBDA * relevance - (1 - MMR_LAMBDA) * max_similarity_to_already_selected
# Higher MMR_LAMBDA favors relevance; lower favors diversity. 0.6 leans toward
# relevance while still penalizing near-duplicate chunks (e.g. the same
# Wikipedia page chunked twice under different source indices).
MMR_LAMBDA = 0.6


RERANK_KEYWORDS = [
    "opening",
    "opener",
    "opening batsman",
    "opening batter",
    "batting",
    "batsman",
    "batter",
    "runs",
    "strike rate",
    "powerplay",
    "indian premier league",
    "ipl",
    "franchise",
    "right-handed",
    "left-handed",
    "top order",
]


def load_generated_queries(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    generated_queries = data.get("generated_queries", [])

    if not generated_queries:
        raise ValueError(f"No generated queries found in: {path}")

    return generated_queries


def keyword_score(text, keywords):
    text_lower = text.lower()

    score = 0
    matched_keywords = []

    for keyword in keywords:
        if keyword.lower() in text_lower:
            score += 1
            matched_keywords.append(keyword)

    return score, matched_keywords


def deduplicate_chunks(chunks):
    unique = {}

    for chunk in chunks:
        chunk_id = chunk["chunk_id"]

        if chunk_id not in unique:
            unique[chunk_id] = chunk
        else:
            if chunk["final_score"] > unique[chunk_id]["final_score"]:
                unique[chunk_id] = chunk

    return list(unique.values())


def cosine_similarity(vec_a, vec_b):
    # Embeddings are stored normalized (normalize_embeddings=True), so the
    # dot product already equals cosine similarity.
    return sum(a * b for a, b in zip(vec_a, vec_b))


def mmr_select(candidates, top_k, lambda_param=MMR_LAMBDA):
    """
    Iteratively selects chunks that are both relevant (high final_score) and
    non-redundant (low embedding similarity to chunks already selected).

    mmr_score = lambda_param * relevance - (1 - lambda_param) * max_similarity

    relevance is final_score min-max normalized to [0, 1] so it's comparable
    in scale to cosine similarity.
    """

    if not candidates:
        return []

    scores = [c["final_score"] for c in candidates]
    min_score, max_score = min(scores), max(scores)
    score_range = (max_score - min_score) or 1.0

    remaining = list(candidates)
    selected = []

    while remaining and len(selected) < top_k:
        best_index = None
        best_mmr_score = float("-inf")
        best_max_similarity = 0.0

        for index, candidate in enumerate(remaining):
            relevance = (candidate["final_score"] - min_score) / score_range

            if selected:
                max_similarity = max(
                    cosine_similarity(candidate["embedding"], chosen["embedding"])
                    for chosen in selected
                )
            else:
                max_similarity = 0.0

            mmr_score = (lambda_param * relevance) - ((1 - lambda_param) * max_similarity)

            if mmr_score > best_mmr_score:
                best_mmr_score = mmr_score
                best_max_similarity = max_similarity
                best_index = index

        chosen = remaining.pop(best_index)
        chosen["mmr_score"] = round(best_mmr_score, 4)
        chosen["max_similarity_to_selected"] = round(best_max_similarity, 4)
        selected.append(chosen)

    return selected


def query_chroma_with_fallback(
    collection,
    query_embedding,
    question_id,
    target_source_type,
    n_results
):
    """
    Retrieval strategy:
    1. Try question_id + source_type
    2. If empty, try question_id only
    3. If empty, try no filter
    """

    filters_to_try = []

    if target_source_type in ["player", "team", "season"]:
        filters_to_try.append({
            "$and": [
                {"question_id": {"$eq": question_id}},
                {"source_type": {"$eq": target_source_type}},
            ]
        })

    filters_to_try.append({
        "question_id": {"$eq": question_id}
    })

    filters_to_try.append(None)

    for where_filter in filters_to_try:
        print("Trying filter:", where_filter)

        if where_filter is None:
            results = collection.query(
                query_embeddings=[query_embedding],
                n_results=n_results,
                include=["documents", "metadatas", "distances", "embeddings"]
            )
        else:
            results = collection.query(
                query_embeddings=[query_embedding],
                n_results=n_results,
                where=where_filter,
                include=["documents", "metadatas", "distances", "embeddings"]
            )

        documents = results.get("documents", [[]])[0]

        if documents:
            print(f"Retrieved {len(documents)} chunks.")
            return results, where_filter

        print("No chunks found with this filter.")

    return results, None


def main():
    generated_queries = load_generated_queries(GENERATED_QUERIES_JSON)

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_collection(COLLECTION_NAME)

    print("Collection count:", collection.count())

    model = SentenceTransformer("all-MiniLM-L6-v2")

    all_retrieved_chunks = []

    for query_item in generated_queries:
        query_text = query_item["query"]
        target_source_type = query_item.get("target_source_type")
        target_entity = query_item.get("target_entity")

        print("\n" + "=" * 80)
        print(f"Running query: {query_text}")
        print(f"Target source type: {target_source_type}")
        print(f"Target entity: {target_entity}")

        query_embedding = model.encode(
            query_text,
            normalize_embeddings=True
        ).tolist()

        results, used_filter = query_chroma_with_fallback(
            collection=collection,
            query_embedding=query_embedding,
            question_id=QUESTION_ID,
            target_source_type=target_source_type,
            n_results=N_RESULTS_PER_QUERY,
        )

        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]
        ids = results.get("ids", [[]])[0]
        embeddings = results.get("embeddings", [[]])[0]

        if not documents:
            print(f"No chunks retrieved for query: {query_text}")
            continue

        for chunk_id, doc, metadata, distance, embedding in zip(ids, documents, metadatas, distances, embeddings):
            vector_similarity = 1 - distance

            k_score, matched_keywords = keyword_score(doc, RERANK_KEYWORDS)

            # Entity bonus: soft rerank, not hard filter
            entity_bonus = 0
            if target_entity:
                metadata_text = " ".join([
                    str(metadata.get("target_entity", "")),
                    str(metadata.get("wikipedia_title", "")),
                ]).lower()

                if target_entity.lower() in metadata_text:
                    entity_bonus = 0.15

            final_score = vector_similarity + (0.08 * k_score) + entity_bonus

            all_retrieved_chunks.append({
                "chunk_id": chunk_id,
                "text": doc,
                "metadata": metadata,
                "triggered_by_query": query_text,
                "target_source_type": target_source_type,
                "target_entity": target_entity,
                "used_filter": used_filter,
                "distance": float(distance),
                "vector_similarity": float(vector_similarity),
                "keyword_score": int(k_score),
                "matched_keywords": matched_keywords,
                "entity_bonus": float(entity_bonus),
                "final_score": float(final_score),
                "embedding": list(embedding),
            })

    if not all_retrieved_chunks:
        print("\nNo chunks were retrieved for any query.")
        print("Most likely reasons:")
        print("1. Chroma DB was not rebuilt after adding Q5 chunks.")
        print("2. Metadata question_id in DB is not exactly q5.")
        print("3. Embeddings were not inserted correctly.")
        return

    deduped_chunks = deduplicate_chunks(all_retrieved_chunks)

    final_chunks = mmr_select(
        candidates=deduped_chunks,
        top_k=FINAL_TOP_K,
        lambda_param=MMR_LAMBDA,
    )

    # Drop the raw embedding vectors before serializing - they're only needed
    # for the MMR similarity computation, not useful in the saved output.
    for chunk in final_chunks:
        chunk.pop("embedding", None)

    output_payload = {
        "question_id": QUESTION_ID,
        "generated_queries_file": str(GENERATED_QUERIES_JSON),
        "retrieval_method": {
            "n_results_per_query": N_RESULTS_PER_QUERY,
            "deduplication": "chunk_id",
            "candidate_scoring": "vector_similarity + 0.08 * keyword_score + entity_bonus",
            "final_selection": (
                f"MMR (Maximal Marginal Relevance), lambda={MMR_LAMBDA} - "
                "balances candidate relevance against embedding-similarity "
                "redundancy with chunks already selected, to avoid filling "
                "top-k with near-duplicate passages from the same source page"
            ),
            "final_top_k": FINAL_TOP_K,
            "fallback_strategy": [
                "question_id + source_type",
                "question_id only",
                "no filter"
            ]
        },
        "final_chunks": final_chunks,
    }

    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=2, ensure_ascii=False)

    print(f"\nSaved final top {FINAL_TOP_K} chunks to: {OUTPUT_JSON}")

    for i, chunk in enumerate(final_chunks, start=1):
        print("\n" + "=" * 80)
        print(f"Rank: {i}")
        print(f"Chunk ID: {chunk['chunk_id']}")
        print(f"Title: {chunk['metadata'].get('wikipedia_title')}")
        print(f"Source type: {chunk['metadata'].get('source_type')}")
        print(f"Question ID: {chunk['metadata'].get('question_id')}")
        print(f"Target entity: {chunk['metadata'].get('target_entity')}")
        print(f"Triggered by: {chunk['triggered_by_query']}")
        print(f"Used filter: {chunk['used_filter']}")
        print(f"Vector similarity: {chunk['vector_similarity']:.4f}")
        print(f"Keyword score: {chunk['keyword_score']}")
        print(f"Entity bonus: {chunk['entity_bonus']}")
        print(f"Final score (relevance): {chunk['final_score']:.4f}")
        print(f"Max similarity to already-selected: {chunk['max_similarity_to_selected']:.4f}")
        print(f"MMR score: {chunk['mmr_score']:.4f}")
        print(f"Matched keywords: {chunk['matched_keywords']}")
        print("Text:")
        print(chunk["text"][:700])


if __name__ == "__main__":
    main()
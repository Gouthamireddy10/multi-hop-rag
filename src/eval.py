import json
from pathlib import Path


QUESTION_IDS = ["q1", "q2", "q3", "q4", "q5"]

LABELS_DIR = Path("outputs/evaluation")
RETRIEVED_CHUNKS_DIR = Path("outputs/retrieved_chunks")
SUMMARY_JSON = Path("outputs/evaluation/precision_summary.json")


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def calculate_precision_for_question(question_id):
    labels_json = LABELS_DIR / f"{question_id}_retrieval_labels.json"
    retrieved_chunks_json = RETRIEVED_CHUNKS_DIR / f"{question_id}_top_5_chunks.json"
    output_json = LABELS_DIR / f"{question_id}_precision.json"

    retrieved_data = load_json(retrieved_chunks_json)
    labels_data = load_json(labels_json)

    retrieved_chunks = retrieved_data.get("final_chunks", [])
    labels = {
        item["chunk_id"]: float(item["label"])
        for item in labels_data.get("labels", [])
    }

    if not retrieved_chunks:
        raise ValueError(f"No retrieved chunks found for {question_id}.")

    strict_relevant = 0
    soft_relevance_sum = 0

    evaluated_chunks = []

    for chunk in retrieved_chunks:
        chunk_id = chunk["chunk_id"]
        label = labels.get(chunk_id, 0)

        # Strict: only label 1 counts
        if label == 1:
            strict_relevant += 1

        # Soft: 1, 0.5, 0 all count directly
        soft_relevance_sum += label

        evaluated_chunks.append({
            "chunk_id": chunk_id,
            "label": label,
            "strict_relevant": label == 1,
            "soft_relevance": label
        })

    total = len(retrieved_chunks)

    strict_precision = strict_relevant / total
    soft_precision = soft_relevance_sum / total

    result = {
        "question_id": question_id,
        "k": total,
        "strict_precision_at_k": round(strict_precision, 4),
        "soft_precision_at_k": round(soft_precision, 4),
        "strict_relevant_chunks": strict_relevant,
        "soft_relevance_sum": soft_relevance_sum,
        "total_retrieved_chunks": total,
        "evaluated_chunks": evaluated_chunks
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    return result


def calculate_precision():
    per_question_results = []

    for question_id in QUESTION_IDS:
        result = calculate_precision_for_question(question_id)
        per_question_results.append(result)

        print(f"\n{question_id}: strict_precision@{result['k']} = "
              f"{result['strict_precision_at_k']}, "
              f"soft_precision@{result['k']} = {result['soft_precision_at_k']}")

    n = len(per_question_results)
    mean_strict_precision = sum(r["strict_precision_at_k"] for r in per_question_results) / n
    mean_soft_precision = sum(r["soft_precision_at_k"] for r in per_question_results) / n

    summary = {
        "questions": [
            {
                "question_id": r["question_id"],
                "k": r["k"],
                "strict_precision_at_k": r["strict_precision_at_k"],
                "soft_precision_at_k": r["soft_precision_at_k"],
            }
            for r in per_question_results
        ],
        "mean_strict_precision_at_k": round(mean_strict_precision, 4),
        "mean_soft_precision_at_k": round(mean_soft_precision, 4),
    }

    SUMMARY_JSON.parent.mkdir(parents=True, exist_ok=True)

    with open(SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 60)
    print("Summary across all 5 questions:")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    calculate_precision()

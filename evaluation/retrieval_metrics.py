import math


def recall_at_k(retrieved, relevant, k=5):

    if not relevant:
        return 0.0

    retrieved_k = set(retrieved[:k])

    return len(retrieved_k & set(relevant)) / len(relevant)


def mrr_at_k(retrieved, relevant, k=5):

    for rank, doc_id in enumerate(retrieved[:k], start=1):

        if doc_id in relevant:
            return 1 / rank

    return 0.0


def ndcg_at_k(retrieved, relevance, k=5):

    def dcg(items):

        return sum(
            (2 ** relevance.get(doc_id, 0) - 1) / math.log2(rank + 1)
            for rank, doc_id in enumerate(items, start=1)
        )

    actual_dcg = dcg(retrieved[:k])

    ideal_ranking = sorted(
        relevance, key=lambda doc_id: relevance[doc_id], reverse=True
    )

    ideal_dcg = dcg(ideal_ranking[:k])

    return actual_dcg / ideal_dcg if ideal_dcg > 0 else 0.0


def evaluate_retrieval(retrieved_docs: list, relevant_docs: dict, k=5):

    # Use original source IDs for evaluation
    retrieved_ids = [
        str((doc.get("metadata") or {}).get("source_id", doc["id"]))
        for doc in retrieved_docs
    ]

    relevant_ids = {str(doc_id) for doc_id in relevant_docs}

    relevance = {str(doc_id): score for doc_id, score in relevant_docs.items()}

    return {
        f"recall@{k}": recall_at_k(retrieved_ids, relevant_ids, k),
        f"mrr@{k}": mrr_at_k(retrieved_ids, relevant_ids, k),
        f"ndcg@{k}": ndcg_at_k(retrieved_ids, relevance, k),
    }

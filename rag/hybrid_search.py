from rag.dense_search import dense_search
from rag.bm25_search import bm25_search


def hybrid_search(
    query: str,
    collection,
    bm25_index: dict,
    candidate_k: int = 20,
    top_k: int = 20,
    rrf_k: int = 60,
) -> list:

    # Step 1: Dense retrieval
    dense_results = dense_search(query=query, collection=collection, top_k=candidate_k)

    # Step 2: Sparse retrieval
    sparse_results = bm25_search(query=query, bm25_index=bm25_index, top_k=candidate_k)

    # Step 3: Initialize fusion scores
    rrf_scores = {}
    result_map = {}

    # Step 4: Combine rankings
    for results in [dense_results, sparse_results]:

        for rank, result in enumerate(results, start=1):

            doc_id = result["id"]

            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)

            # Preserve document and metadata
            result_map[doc_id] = result

    # Step 5: Sort by RRF score
    ranked_ids = sorted(rrf_scores, key=lambda doc_id: rrf_scores[doc_id], reverse=True)

    # Step 6: Return top candidates
    return [
        {
            "id": doc_id,
            "text": result_map[doc_id]["text"],
            "metadata": result_map[doc_id]["metadata"],
            "rrf_score": rrf_scores[doc_id],
        }
        for doc_id in ranked_ids[:top_k]
    ]

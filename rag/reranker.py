def rerank_results(
    query: str, documents: list, reranker, top_k: int = 5, batch_size: int = 32
) -> list:

    if not query.strip():
        raise ValueError("Query cannot be empty")

    if not documents:
        return []

    # Step 1: Create query-document pairs
    query_doc_pairs = [[query, doc["text"]] for doc in documents]

    # Step 2: Generate relevance scores
    scores = reranker.predict(
        query_doc_pairs, batch_size=batch_size, show_progress_bar=False
    )

    # Step 3: Attach scores without modifying input
    ranked_docs = [
        {**doc, "rerank_score": float(score)} for doc, score in zip(documents, scores)
    ]

    # Step 4: Sort by relevance
    ranked_docs.sort(key=lambda x: x["rerank_score"], reverse=True)

    # Step 5: Return top-K
    return ranked_docs[:top_k]

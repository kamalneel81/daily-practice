def dense_search(query: str, collection, top_k: int = 10) -> list:

    if not query.strip():
        raise ValueError("Query cannot be empty")

    total_docs = collection.count()

    if total_docs == 0:
        return []

    top_k = min(top_k, total_docs)

    result = collection.query(
        query_texts=[query],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    dense_results = []

    for doc_id, text, metadata, distance in zip(
        result["ids"][0],
        result["documents"][0],
        result["metadatas"][0],
        result["distances"][0],
    ):

        dense_results.append(
            {
                "id": doc_id,
                "text": text,
                "metadata": metadata,
                "distance": float(distance),
            }
        )

    return dense_results

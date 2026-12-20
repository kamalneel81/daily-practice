import re
from rank_bm25 import BM25Okapi


def tokenize(text: str) -> list:

    return re.findall(r"\b\w+\b", text.lower())


def build_bm25_index(chunks: list) -> dict:

    if not chunks:
        return {"model": None, "chunks": []}

    tokenized_corpus = [tokenize(chunk["text"]) for chunk in chunks]

    bm25 = BM25Okapi(tokenized_corpus)

    return {"model": bm25, "chunks": chunks}


def bm25_search(query: str, bm25_index: dict, top_k: int = 10) -> list:

    if not query.strip():
        raise ValueError("Query cannot be empty")

    bm25 = bm25_index["model"]
    chunks = bm25_index["chunks"]

    if bm25 is None or not chunks:
        return []

    tokenized_query = tokenize(query)

    if not tokenized_query:
        return []

    scores = bm25.get_scores(tokenized_query)

    ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)

    results = []

    for idx in ranked_indices:

        # Exclude zero-relevance results
        if scores[idx] <= 0:
            continue

        chunk = chunks[idx]

        results.append(
            {
                "id": chunk["id"],
                "text": chunk["text"],
                "metadata": chunk["metadata"],
                "bm25_score": float(scores[idx]),
            }
        )

        if len(results) >= top_k:
            break

    return results

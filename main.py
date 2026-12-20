import time

from data.documents import documents

from rag.config import initialize_rag

from rag.ingestion import ingest_documents
from rag.bm25_search import build_bm25_index

from rag.hybrid_search import hybrid_search
from rag.reranker import rerank_results

from llm.llm import generate_answer

from evaluation.retrieval_metrics import evaluate_retrieval
from evaluation.generation_metrics import evaluate_generation

# Initialize RAG components
components = initialize_rag()

collection = components["collection"]
reranker = components["reranker"]


# Ingest documents
chunks = ingest_documents(
    documents=documents, collection=collection, chunk_size=150, overlap=30
)

# Build BM25 index
bm25_index = build_bm25_index(chunks)


def retrieve_and_rerank(query: str, candidate_k=20, final_top_k=5):

    # Step 1: Hybrid retrieval
    hybrid_results = hybrid_search(
        query=query,
        collection=collection,
        bm25_index=bm25_index,
        candidate_k=candidate_k,
        top_k=candidate_k,
    )

    # Step 2: Cross-Encoder reranking
    final_results = rerank_results(
        query=query, documents=hybrid_results, reranker=reranker, top_k=final_top_k
    )

    return final_results


def rag_pipeline(
    query: str, relevant_docs: dict = None, run_generation_evaluation: bool = False
):

    start_time = time.perf_counter()

    # Step 1: Retrieval + reranking
    retrieval_start = time.perf_counter()

    retrieved_docs = retrieve_and_rerank(query=query, candidate_k=20, final_top_k=5)

    retrieval_latency = time.perf_counter() - retrieval_start

    # Step 2: LLM generation
    generation_start = time.perf_counter()

    generated_result = generate_answer(query=query, retrieved_docs=retrieved_docs)

    generation_latency = time.perf_counter() - generation_start

    # Step 3: Retrieval evaluation, if ground truth exists
    retrieval_metrics = None

    if relevant_docs is not None:

        retrieval_metrics = evaluate_retrieval(
            retrieved_docs=retrieved_docs, relevant_docs=relevant_docs, k=5
        )

    # Step 4: Generation evaluation, if requested
    generation_metrics = None

    if run_generation_evaluation:

        generation_metrics = evaluate_generation(
            query=query,
            retrieved_docs=retrieved_docs,
            generated_result=generated_result,
        )

    total_latency = time.perf_counter() - start_time

    # Step 5: Final response
    return {
        "query": query,
        "answer": generated_result["answer"],
        "citations": generated_result["citations"],
        "insufficient_context": generated_result["insufficient_context"],
        "retrieved_sources": [
            (doc.get("metadata") or {}).get("source_id", doc["id"])
            for doc in retrieved_docs
        ],
        "retrieved_documents": retrieved_docs,
        "evaluation": {
            "retrieval": retrieval_metrics,
            "generation": generation_metrics,
        },
        "performance": {
            "retrieval_latency_sec": round(retrieval_latency, 3),
            "generation_latency_sec": round(generation_latency, 3),
            "total_latency_sec": round(total_latency, 3),
        },
        "token_usage": generated_result["usage"],
    }

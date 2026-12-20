import chromadb

from chromadb.utils import embedding_functions
from sentence_transformers import CrossEncoder

# Configuration
CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "employee_policy"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def initialize_rag():

    # Initialize persistent ChromaDB
    db_client = chromadb.PersistentClient(path=CHROMA_PATH)

    # Initialize embedding function
    embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBEDDING_MODEL
    )

    # Create or retrieve collection
    collection = db_client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_fn,
        metadata={"hnsw:space": "cosine"},
    )

    # Initialize cross-encoder
    reranker = CrossEncoder(RERANKER_MODEL)

    return {
        "client": db_client,
        "collection": collection,
        "embedding_fn": embedding_fn,
        "reranker": reranker,
    }

import hashlib


def generate_chunk_id(document_id: str, chunk_index: int, text: str) -> str:

    content = f"{document_id}:{chunk_index}:{text}"

    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def chunk_document(document: dict, chunk_size: int = 150, overlap: int = 30) -> list:

    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Invalid chunk_size or overlap")

    words = document["text"].split()
    chunks = []

    step = chunk_size - overlap

    for start in range(0, len(words), step):

        chunk_words = words[start : start + chunk_size]

        if not chunk_words:
            continue

        chunk_text = " ".join(chunk_words)

        chunk_index = len(chunks)

        chunks.append(
            {
                "id": generate_chunk_id(document["id"], chunk_index, chunk_text),
                "text": chunk_text,
                "metadata": {
                    "source_id": str(document["id"]),
                    "title": str(document.get("title", "")),
                    "chunk_index": chunk_index,
                },
            }
        )

    return chunks


def ingest_documents(
    documents: list, collection, chunk_size: int = 150, overlap: int = 30
) -> list:

    all_chunks = []

    # Process each document
    for document in documents:

        chunks = chunk_document(document, chunk_size=chunk_size, overlap=overlap)

        all_chunks.extend(chunks)

    if not all_chunks:
        return []

    # Prepare ChromaDB payload
    ids = [chunk["id"] for chunk in all_chunks]

    texts = [chunk["text"] for chunk in all_chunks]

    metadatas = [chunk["metadata"] for chunk in all_chunks]

    # Upsert documents into ChromaDB
    collection.upsert(ids=ids, documents=texts, metadatas=metadatas)

    return all_chunks

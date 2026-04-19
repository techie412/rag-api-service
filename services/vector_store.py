import chromadb
from typing import Any


class VectorStore:
    def __init__(self, persist_dir: str = "./chroma_db"):
        # PersistentClient saves data to disk at persist_dir.
        # Every time the app restarts, data is still there.
        # If the folder doesn't exist, ChromaDB creates it automatically.
        self.client = chromadb.PersistentClient(path=persist_dir)

        # A collection is like a table in a regular database.
        # get_or_create means: use it if it exists, create it if it doesn't.
        # hnsw:space = "cosine" tells ChromaDB to measure similarity
        # using cosine similarity — best for text embeddings.
        self.collection = self.client.get_or_create_collection(
            name="documents",
            metadata={"hnsw:space": "cosine"},
        )

    # ─── SAVE ─────────────────────────────────────────────────────────────────

    def save(
        self,
        doc_id: str,
        doc_name: str,
        chunks: list[dict],
        embeddings: list[list[float]],
    ) -> None:
        # ChromaDB needs 4 parallel lists — all same length, same order.
        # ids       → unique string identifier for each chunk
        # embeddings → the vector for each chunk (list of 384 numbers)
        # documents  → the raw text of each chunk (ChromaDB stores this too)
        # metadatas  → any extra info we want to store alongside the chunk

        ids = [
            f"{doc_id}_chunk_{chunk['chunk_index']}"
            for chunk in chunks
        ]
        # Example id: "abc-123_chunk_0", "abc-123_chunk_1" etc.
        # This makes every chunk globally unique across all documents.

        documents = [chunk["text"] for chunk in chunks]

        metadatas = [
            {
                "doc_id": doc_id,
                "doc_name": doc_name,
                "chunk_index": chunk["chunk_index"],
                "char_count": chunk["char_count"],
            }
            for chunk in chunks
        ]

        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )

    # ─── SEARCH ───────────────────────────────────────────────────────────────

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        # query_embeddings takes a list of query vectors.
        # We only search one query at a time so we wrap it in a list.
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            # Tell ChromaDB what to return alongside the IDs.
            include=["documents", "metadatas", "distances"],
        )

        # ChromaDB returns results wrapped in an extra list (because you can
        # query multiple embeddings at once). We always query one at a time
        # so we unwrap [0] to get a flat list of results.
        docs = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0]

        # Zip the three lists together into clean dicts for easy use.
        return [
            {
                "text": doc,
                "doc_id": meta["doc_id"],
                "doc_name": meta["doc_name"],
                "chunk_index": meta["chunk_index"],
                "distance": round(distance, 4),
                # distance is 0 = identical, 1 = completely different
                # we convert to a friendlier "score" where 1 = perfect match
                "score": round(1 - distance, 4),
            }
            for doc, meta, distance in zip(docs, metadatas, distances)
        ]

    # ─── DELETE ───────────────────────────────────────────────────────────────

    def delete_document(self, doc_id: str) -> int:
        # First find all chunk IDs belonging to this document.
        results = self.collection.get(
            where={"doc_id": doc_id},  # filter by metadata field
            include=[],                # we only need the IDs, nothing else
        )
        ids = results["ids"]

        if not ids:
            return 0  # document not found

        # Delete all chunks belonging to this document in one call.
        self.collection.delete(ids=ids)
        return len(ids)  # return how many chunks were deleted

    # ─── LIST ─────────────────────────────────────────────────────────────────

    def list_documents(self) -> list[dict[str, Any]]:
        # Fetch all metadata from the collection.
        results = self.collection.get(include=["metadatas"])

        # Multiple chunks belong to the same document.
        # We use a dict keyed by doc_id to deduplicate and count chunks.
        docs: dict[str, dict] = {}
        for meta in results["metadatas"]:
            doc_id = meta["doc_id"]
            if doc_id not in docs:
                docs[doc_id] = {
                    "doc_id": doc_id,
                    "doc_name": meta["doc_name"],
                    "total_chunks": 0,
                }
            docs[doc_id]["total_chunks"] += 1

        return list(docs.values())

    # ─── STATS ────────────────────────────────────────────────────────────────

    def total_chunks(self) -> int:
        # Returns the total number of chunks stored across all documents.
        return self.collection.count()


import time
import chromadb
from sentence_transformers import SentenceTransformer


class VectorStore:
    def __init__(self):
        self.embedding_model = SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2"
        )

        self.client = chromadb.PersistentClient(
            path="./chroma_db"
        )

        self.collection = self.client.get_or_create_collection(
            name="production_rag_documents",
            metadata={"hnsw:space": "cosine"}
        )

    def add_documents(self, chunks, document_id):
        if not chunks:
            raise ValueError("No text chunks provided")

        embeddings = self.embedding_model.encode(
            chunks,
            normalize_embeddings=True
        ).tolist()

        ids = [
            f"{document_id}_{i}"
            for i in range(len(chunks))
        ]

        metadatas = [
            {
                "document_id": document_id,
                "chunk_index": i
            }
            for i in range(len(chunks))
        ]

        self.collection.upsert(
            ids=ids,
            documents=chunks,
            embeddings=embeddings,
            metadatas=metadatas
        )

        return len(chunks)

    def search_with_metrics(
        self,
        query,
        top_k=3,
        document_id=None
    ):
        embedding_start = time.perf_counter()

        query_embedding = self.embedding_model.encode(
            [query],
            normalize_embeddings=True
        ).tolist()

        embedding_time = (
            time.perf_counter() - embedding_start
        ) * 1000

        where = None

        if document_id:
            where = {"document_id": document_id}

        search_start = time.perf_counter()

        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=top_k,
            where=where
        )

        search_time = (
            time.perf_counter() - search_start
        ) * 1000

        timings = {
            "embedding_time_ms": round(embedding_time, 2),
            "vector_search_time_ms": round(search_time, 2)
        }

        return results, timings

    def search(self, query, top_k=3, document_id=None):
        results, _ = self.search_with_metrics(
            query=query,
            top_k=top_k,
            document_id=document_id
        )

        return results

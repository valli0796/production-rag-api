
import sys
from pathlib import Path

from app.retrieval.vector_store import VectorStore


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCUMENT_ID = "e8e60bbb-d6a0-4762-a19e-05b2dc85e997"


def inspect_chunks():
    vector_store = VectorStore()

    results = vector_store.collection.get(
        where={"document_id": DOCUMENT_ID},
        include=["documents", "metadatas"]
    )

    documents = results.get("documents", [])
    metadatas = results.get("metadatas", [])
    ids = results.get("ids", [])

    if not documents:
        print("No chunks found. Please ingest the PDF first.")
        return

    print("\n========== DOCUMENT CHUNK INSPECTION ==========")
    print(f"Total chunks: {len(documents)}")

    for chunk_id, document, metadata in zip(
        ids, documents, metadatas
    ):
        print("\n" + "=" * 70)
        print(f"Chunk ID: {chunk_id}")
        print(f"Chunk Index: {metadata.get('chunk_index')}")
        print("-" * 70)
        print(document)

    print("\n========== INSPECTION COMPLETED ==========")


if __name__ == "__main__":
    sys.path.insert(0, str(PROJECT_ROOT))
    inspect_chunks()

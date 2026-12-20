
from app.retrieval.vector_store import VectorStore


def test_vector_store():
    store = VectorStore()

    chunks = [
        (
            "Retrieval Augmented Generation combines retrieval "
            "with language models."
        ),
        "ChromaDB is a vector database used to store embeddings.",
        "FastAPI is a Python framework for building APIs."
    ]

    count = store.add_documents(
        chunks,
        "test_document"
    )

    assert count == 3

    results = store.search(
        "What is Retrieval Augmented Generation?",
        top_k=2
    )

    assert len(results["documents"][0]) == 2

    print("Vector database test passed!")
    print(results["documents"][0])

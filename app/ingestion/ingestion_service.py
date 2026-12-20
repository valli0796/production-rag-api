import uuid

from app.ingestion.pdf_loader import extract_text_from_pdf
from app.ingestion.text_splitter import split_text
from app.retrieval.vector_store import VectorStore


def ingest_pdf(file_path: str):
    document_id = str(uuid.uuid4())

    text = extract_text_from_pdf(file_path)

    if not text.strip():
        raise ValueError("The uploaded PDF contains no extractable text.")

    chunks = split_text(text)

    vector_store = VectorStore()
    total_chunks = vector_store.add_documents(chunks, document_id)

    return {
        "document_id": document_id,
        "total_chunks": total_chunks,
        "status": "success"
    }

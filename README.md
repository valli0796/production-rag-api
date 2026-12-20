1.TITLE:Production RAG API

![Production RAG API CI](https://github.com/valli0796/production-rag-api/actions/workflows/ci.yml/badge.svg)

A production-oriented Retrieval-Augmented Generation (RAG) system built using FastAPI, ChromaDB, Sentence Transformers, Ollama, and Redis.

The system allows users to upload PDF documents, retrieve relevant information, and generate context-aware answers using a local LLM.

2.Features

- PDF document ingestion and text extraction
- Semantic search using ChromaDB
- Sentence Transformers embeddings
- Cross-encoder document reranking
- Local LLM integration using Ollama
- Redis-based response caching
- Redis-based API rate limiting
- Request validation and error handling
- API logging and performance monitoring
- Health and metrics endpoints
- Automated testing with Pytest
- Docker containerization
- Docker Hub image publishing

3.Technology Stack

| Component | Technology |
|---|---|
| Backend | FastAPI |
| Programming Language | Python |
| Vector Database | ChromaDB |
| Embedding Model | all-MiniLM-L6-v2 |
| Reranking Model | cross-encoder/ms-marco-MiniLM-L-6-v2 |
| LLM | Llama 3.2 3B via Ollama |
| Cache | Redis |
| API Documentation | Swagger / OpenAPI |
| Testing | Pytest |
| Containerization | Docker |

4.Architecture

1. User uploads a PDF document.
2. The API extracts and splits document text into chunks.
3. Sentence Transformers converts chunks into embeddings.
4. ChromaDB stores document chunks and embeddings.
5. User submits a question.
6. Redis checks whether an answer is already cached.
7. ChromaDB retrieves relevant chunks.
8. Cross-encoder reranks retrieved chunks.
9. Ollama generates an answer using the retrieved context.
10. Redis caches the generated answer for future requests.

5.API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | API information |
| `/health` | GET | Health check |
| `/model-status` | GET | Model availability |
| `/ingest` | POST | Upload and process PDF |
| `/retrieve` | POST | Retrieve relevant chunks |
| `/ask` | POST | Generate document-based answers |
| `/generate` | POST | Generate an LLM response |
| `/metrics` | GET | Application performance metrics |

Swagger documentation: `http://localhost:8000/docs`

6.Performance

Initial Redis cache benchmark:

- Average cache miss: 9056.24 ms
- Average cache hit: 5.94 ms
- Measured latency reduction: 99.93%

These results are from two benchmark question pairs in the local environment and are not a general performance guarantee.

7.Docker Hub

Docker image: `valli0796/production-rag-api`

Docker Hub: https://hub.docker.com/r/valli0796/production-rag-api

Pull the image:docker pull valli0796/production-rag-api:1.0.0


8.Run Locally

Clone the repository:
git clone https://github.com/valli0796/production-rag-api.git
cd production-rag-api

Create a virtual environment:python -m venv venv

Activate it on Windows:venv\Scripts\activate

Install dependencies:pip install -r requirements.txt

Configure your `.env` file and start Ollama and Redis.

Run the API:uvicorn app.main:app --reload

Open Swagger:http://localhost:8000/docs

9.Testing

Run automated tests:python -m pytest tests/ -v

Run code quality checks:flake8 app/ tests/ evaluation/

10.Project Goals

This project demonstrates practical implementation of RAG pipelines, semantic retrieval, reranking, caching, API reliability, monitoring, automated testing, and containerization.

11.Author

GitHub: https://github.com/valli0796

12.System Architecture

![Production RAG API Architecture](docs/images/architecture.png)
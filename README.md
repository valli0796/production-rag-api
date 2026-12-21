TITLE: Production RAG API

![Production RAG API CI](https://github.com/valli0796/production-rag-api/actions/workflows/ci.yml/badge.svg)

A production-oriented Retrieval-Augmented Generation (RAG) API built using FastAPI, ChromaDB, Sentence Transformers, Ollama, and Redis.

The system allows users to upload PDF documents, retrieve relevant information, and generate context-aware answers using a locally hosted Large Language Model.

1.Project Overview

The Production RAG API transforms a basic RAG pipeline into a backend service with production-focused capabilities such as caching, rate limiting, request validation, logging, monitoring, automated testing, and Docker-based deployment.

It is designed to provide relevant document-based answers while improving response efficiency and API reliability.

2.System Architecture

![Production RAG API Architecture](docs/images/architecture.png)

3.RAG Workflow

1. User uploads a PDF document through the API.
2. The document is validated and its text is extracted.
3. Extracted text is divided into smaller chunks.
4. Sentence Transformers generates embeddings.
5. ChromaDB stores the document chunks and embeddings.
6. User submits a natural-language question.
7. Redis checks whether the answer is already cached.
8. ChromaDB retrieves relevant document chunks.
9. Cross-Encoder reranks the retrieved chunks.
10. Ollama generates an answer using the retrieved context.
11. The response and performance metrics are returned.
12. Successful answers are cached in Redis for future requests.

4.Key Features

1. PDF Document Ingestion
- Upload PDF documents through FastAPI.
- Validate file extensions and PDF signatures.
- Reject empty and invalid PDF files.
- Enforce a maximum upload size of 10 MB.
- Extract text and split it into chunks.
- Generate embeddings and store them in ChromaDB.

2. Semantic Search and Retrieval
- Generate embeddings using Sentence Transformers.
- Store and search document embeddings using ChromaDB.
- Retrieve relevant document chunks.
- Support document-specific retrieval.

3. Cross-Encoder Reranking
- Retrieve candidate document chunks.
- Rerank candidates using a Cross-Encoder model.
- Improve the relevance of the final context supplied to the LLM.

4. LLM-Based Answer Generation
- Use Ollama with the `llama3.2:3b` model.
- Generate answers using retrieved document context.
- Apply context-grounded prompting.
- Avoid intentionally generating answers from outside the supplied document context.

5. Redis Response Caching
- Cache successful RAG responses.
- Generate SHA-256-based cache keys.
- Use a one-hour cache expiration.
- Reduce repeated question-answering latency.
- Allow the API to continue when Redis is temporarily unavailable.

6. API Rate Limiting
- Implement Redis-based rate limiting.
- Allow up to 10 requests per IP address within a 60-second window.
- Return HTTP 429 when the limit is exceeded.
- Use Redis atomic operations for request counting.

7. Logging and Monitoring
- Log incoming API requests and responses.
- Record request processing time.
- Store logs using a rotating file handler.
- Track successful and failed requests.
- Monitor average response time and application uptime.
- Expose application metrics through an API endpoint.

8. API Security and Validation
- Validate API request fields using Pydantic.
- Enforce question and prompt length limits.
- Validate uploaded PDF files.
- Return structured error responses.
- Implement global exception handling.

9. Automated Testing
- Use Pytest for automated API and vector-store tests.
- Use Flake8 for code quality checks.
- Integrate automated testing into GitHub Actions.

10. Dockerization
- Package the API and its dependencies into a Docker image.
- Use Docker named volumes for persistent ChromaDB storage.
- Support Docker-based API execution.
- Publish the Docker image to Docker Hub.

5.Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python 3.13 |
| Backend Framework | FastAPI |
| LLM | Ollama - Llama 3.2 3B |
| Embedding Model | Sentence Transformers - all-MiniLM-L6-v2 |
| Reranking Model | Cross-Encoder - ms-marco-MiniLM-L-6-v2 |
| Vector Database | ChromaDB |
| Caching | Redis |
| PDF Processing | PyMuPDF |
| API Server | Uvicorn |
| Validation | Pydantic |
| Testing | Pytest |
| Code Quality | Flake8 |
| Containerization | Docker |
| CI/CD | GitHub Actions |
| Version Control | Git and GitHub |

6.API Documentation

FastAPI provides interactive API documentation through Swagger UI and ReDoc.

Swagger UI:`http://localhost:8000/docs`

ReDoc:`http://localhost:8000/redoc`

7.Available API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API welcome message |
| GET | `/health` | Application health check |
| GET | `/metrics` | Application performance metrics |
| GET | `/model-status` | Check LLM availability |
| POST | `/generate` | Generate an LLM response |
| POST | `/ingest` | Upload and ingest a PDF |
| POST | `/retrieve` | Retrieve relevant document chunks |
| POST | `/ask` | Ask questions about an uploaded document |

8.API Documentation & Screenshots

1. Swagger API Documentation

![Swagger API Documentation](docs/images/swagger-docs.png)

2. PDF Document Ingestion

![PDF Ingestion](docs/images/api/pdf-ingestion.png)

3. RAG Question Answering

![RAG Answer](docs/images/api/rag-answer.png)

4. API Performance Metrics

![API Metrics](docs/images/api/metrics.png)

9.Project Structure

production-rag-api/
│
├── app/
│   ├── api/
│   ├── core/
│   ├── ingestion/
│   ├── retrieval/
│   │   ├── vector_store.py
│   │   ├── reranker.py
│   │   └── retrieval_service.py
│   ├── generation/
│   ├── services/
│   │   ├── rag_service.py
│   │   ├── llm_service.py
│   │   ├── cache_service.py
│   │   ├── rate_limit_service.py
│   │   ├── logging_service.py
│   │   └── metrics_service.py
│   └── main.py
│
├── tests/
├── evaluation/
├── scripts/
├── docker/
├── docs/
│   └── images/
│       ├── architecture.png
│       ├── swagger-docs.png
│       └── api/
│           ├── pdf-ingestion.png
│           ├── rag-answer.png
│           └── metrics.png
│
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── .env.example
├── .gitignore
├── .dockerignore
├── Dockerfile
├── requirements.txt
└── README.md

10.Installation and Setup

10.1 Prerequisites

Install the following tools:

- Python 3.13
- Git
- Docker Desktop
- Ollama
- Redis

1. Clone the Repository

git clone https://github.com/valli0796/production-rag-api.git

cd production-rag-api


2. Create a Virtual Environment:python -m venv venv

Activate the environment on Windows:.\venv\Scripts\Activate.ps1

3. Install Dependencies

python -m pip install --upgrade pip

pip install -r requirements.txt


4. Configure Environment Variables

Create a `.env` file using `.env.example` as a template.

APP_NAME=Production RAG API
APP_ENV=development
DEBUG=True

OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.2:3b

EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2

CHROMA_PERSIST_DIRECTORY=./chroma_db

REDIS_URL=redis://localhost:6379/0

DATABASE_URL=sqlite:///./rag_app.db

5. Start Ollama

Pull the required model:ollama pull llama3.2:3b

Start Ollama:ollama serve

6. Start Redis

Run Redis using Docker:

docker run -d \
  --name production-rag-redis \
  -p 6379:6379 \
  redis:7-alpine

Verify Redis:docker exec production-rag-redis redis-cli ping

Expected output:PONG

7. Run the FastAPI Application

uvicorn app.main:app --reload

Open the API documentation:`http://localhost:8000/docs`

11.Docker Deployment

The project is containerized using Docker.

12.Docker Hub Image

Repository: https://hub.docker.com/r/valli0796/production-rag-api

Available tags:
- `1.0.0`
- `latest`

13.Pull the Docker Image

docker pull valli0796/production-rag-api:1.0.0

14.Run the API Container

Make sure Ollama and Redis are running on the host machine and that the `.env` file is available.

powershell
docker run -d `
  --name production-rag-api `
  -p 8000:8000 `
  --env-file .env `
  -e OLLAMA_BASE_URL=http://host.docker.internal:11434 `
  -e REDIS_URL=redis://host.docker.internal:6379/0 `
  -v production-rag-chroma:/app/chroma_db `
  valli0796/production-rag-api:1.0.0

Check running containers:docker ps

Check API logs:docker logs production-rag-api

Access Swagger UI:`http://localhost:8000/docs`

Note: The API container uses Ollama and Redis running on the Docker host. The named Docker volume preserves ChromaDB data across API container replacements.

15.Testing

Run automated tests:python -m pytest tests/ -v

Run Flake8:flake8 app/ tests/ evaluation/ scripts/

16.Test Results

- 7 automated tests passed.
- API endpoint tests completed successfully.
- Vector-store test completed successfully.
- Flake8 checks completed without reported issues.

17.Redis Cache Benchmark

Initial two-question benchmark:

| Metric | Result |
|---|---:|
| Average cache miss time | 9056.24 ms |
| Average cache hit time | 5.94 ms |
| Measured latency reduction | 99.93% |

The benchmark demonstrates the benefit of caching repeated questions in the tested environment. Results may vary depending on hardware, model loading, and workload.

18.Performance Monitoring

The `/metrics` endpoint provides:

- Total API requests
- Successful requests
- Failed requests
- Average response time
- Application uptime
- HTTP status code distribution

The `/ask` response also includes performance measurements such as:

- Embedding time
- Vector search time
- Reranking time
- LLM generation time
- Cache lookup time
- Total API processing time

Note: Current application metrics are maintained in memory and reset when the application restarts. They are not a persistent, distributed monitoring store.

19.Continuous Integration

GitHub Actions automatically runs the following checks when code is pushed to the `main` branch or a pull request targets it:

1. Check out the repository.
2. Set up Python 3.13.
3. Install project dependencies.
4. Run Flake8.
5. Execute Pytest.

CI workflow:`.github/workflows/ci.yml`

20.Future Enhancements

- Add distributed persistent monitoring.
- Integrate Langfuse for LLM tracing and observability.
- Add streaming LLM responses.
- Implement advanced RAG evaluation in CI.
- Add authentication and authorization.
- Add cloud deployment.
- Introduce more comprehensive load and stress testing.

GitHub: https://github.com/valli0796


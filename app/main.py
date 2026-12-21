
import os
import tempfile
import time
import httpx

from fastapi import (
    FastAPI,
    UploadFile,
    File,
    HTTPException,
    Depends,
    Request
)

from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app.core.config import settings
from app.services.llm_service import generate_response
from app.ingestion.ingestion_service import ingest_pdf
from app.retrieval.retrieval_service import retrieve_documents
from app.services.rag_service import answer_question
from app.services.rate_limit_service import check_rate_limit
from app.services.logging_service import logger
from app.services.metrics_service import record_request, get_metrics


tags_metadata = [
    {
        "name": "System",
        "description": "API information, health checks and monitoring."
    },
    {
        "name": "Model",
        "description": (
            "Check configured LLM availability and generate text."
        )
    },
    {
        "name": "Document Management",
        "description": "Upload and process PDF documents."
    },
    {
        "name": "Retrieval",
        "description": "Retrieve relevant document chunks."
    },
    {
        "name": "RAG Question Answering",
        "description": (
            "Ask questions and receive answers grounded "
            "in uploaded documents."
        )
    }
]


app = FastAPI(
    title=settings.APP_NAME,
    description="""
## Production RAG API

A Retrieval Augmented Generation API built using:

- **FastAPI** – REST API framework
- **ChromaDB** – Vector database
- **Sentence Transformers** – Text embeddings
- **CrossEncoder** – Document reranking
- **Ollama / Groq** – Language model inference
- **Redis** – Response caching and rate limiting

### Main workflow

1. Upload a PDF document.
2. Extract and split document text into chunks.
3. Generate embeddings and store them in ChromaDB.
4. Retrieve relevant chunks for a question.
5. Rerank the retrieved chunks.
6. Generate an answer using the configured language model.
7. Cache successful answers using Redis.

Use the endpoints below to interact with the API.
""",
    version="1.1.0",
    openapi_tags=tags_metadata,
    docs_url="/docs",
    redoc_url="/redoc"
)


@app.exception_handler(Exception)
async def global_exception_handler(
    request: Request,
    error: Exception
):
    logger.exception(
        f"Unhandled exception | Path: {request.url.path} | "
        f"Error: {error}"
    )

    return JSONResponse(
        status_code=500,
        content={
            "status": "error",
            "message": (
                "An unexpected server error occurred. "
                "Please try again later."
            )
        }
    )


@app.middleware("http")
async def monitor_requests(request: Request, call_next):
    start_time = time.perf_counter()

    logger.info(
        f"Incoming request | Method: {request.method} | "
        f"Path: {request.url.path}"
    )

    try:
        response = await call_next(request)

        process_time = (
            time.perf_counter() - start_time
        ) * 1000

        response.headers["X-Process-Time-Ms"] = str(
            round(process_time, 2)
        )

        record_request(
            status_code=response.status_code,
            response_time_ms=process_time
        )

        logger.info(
            f"Request completed | Method: {request.method} | "
            f"Path: {request.url.path} | "
            f"Status: {response.status_code} | "
            f"Time: {process_time:.2f} ms"
        )

        return response

    except Exception as error:
        process_time = (
            time.perf_counter() - start_time
        ) * 1000

        logger.exception(
            f"Request failed | Path: {request.url.path} | "
            f"Error: {error}"
        )

        raise


class GenerateRequest(BaseModel):
    prompt: str = Field(
        ...,
        min_length=1,
        max_length=5000,
        description="Text prompt sent to the language model."
    )


class AskRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=3,
        max_length=1000,
        description="Question to ask about the uploaded document."
    )

    document_id: str = Field(
        ...,
        min_length=1,
        max_length=100,
        description="Unique identifier of the uploaded document."
    )


class RetrieveRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=3,
        max_length=1000,
        description=(
            "Question used to retrieve relevant document chunks."
        )
    )

    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Maximum number of relevant chunks to retrieve."
    )

    document_id: str = Field(
        ...,
        min_length=1,
        max_length=100,
        description="Unique identifier of the uploaded document."
    )


@app.get(
    "/",
    tags=["System"],
    summary="API welcome endpoint",
    description="Check whether the Production RAG API is running."
)
async def root():
    return {
        "message": "Production RAG API is running",
        "status": "success"
    }


@app.get(
    "/health",
    tags=["System"],
    summary="Health check",
    description="Check the basic health status of the API."
)
async def health_check():
    return {
        "status": "healthy",
        "application": settings.APP_NAME
    }


@app.get(
    "/metrics",
    tags=["System"],
    summary="API performance metrics",
    description=(
        "Get request counts, response times, status codes and uptime."
    )
)
async def api_metrics():
    return {
        "application": settings.APP_NAME,
        "metrics": get_metrics()
    }


@app.get(
    "/model-status",
    tags=["Model"],
    summary="Check LLM availability",
    description=(
        "Check the configured Groq or Ollama provider "
        "and list available models."
    ),
    responses={
        503: {"description": "Model service is unavailable."}
    }
)
async def model_status():
    provider = settings.LLM_PROVIDER.strip().lower()

    logger.info(
        f"Active LLM provider: {provider}"
    )

    try:
        if provider == "groq":
            if not settings.GROQ_API_KEY:
                raise RuntimeError(
                    "Groq API key is not configured"
                )

            url = (
                "https://api.groq.com/openai/v1/models"
            )

            headers = {
                "Authorization": (
                    f"Bearer {settings.GROQ_API_KEY}"
                )
            }

            async with httpx.AsyncClient(
                timeout=15.0
            ) as client:
                response = await client.get(
                    url,
                    headers=headers
                )

                response.raise_for_status()

            models = response.json().get("data", [])

            return {
                "status": "connected",
                "provider": "groq",
                "model": settings.GROQ_MODEL,
                "available_models": [
                    model.get("id") for model in models
                ]
            }

        elif provider == "ollama":
            url = (
                f"{settings.OLLAMA_BASE_URL}/api/tags"
            )

            async with httpx.AsyncClient(
                timeout=10.0
            ) as client:
                response = await client.get(url)
                response.raise_for_status()

            models = response.json().get("models", [])

            return {
                "status": "connected",
                "provider": "ollama",
                "model": settings.OLLAMA_MODEL,
                "available_models": [
                    model.get("name") for model in models
                ]
            }

        else:
            raise ValueError(
                f"Unsupported LLM provider: {provider}"
            )

    except Exception as error:
        logger.exception(
            f"Model service check failed | "
            f"Provider: {provider} | Error: {error}"
        )

        raise HTTPException(
            status_code=503,
            detail="Model service is currently unavailable"
        )


@app.post(
    "/generate",
    tags=["Model"],
    summary="Generate text",
    description=(
        "Generate a response using the configured "
        "Groq or Ollama language model."
    )
)
async def generate_text(request: GenerateRequest):
    try:
        answer = await generate_response(request.prompt)

        return {
            "status": "success",
            "answer": answer
        }

    except Exception as error:
        logger.exception(
            f"Generation failed: {error}"
        )

        raise HTTPException(
            status_code=500,
            detail="Text generation failed"
        )


@app.post(
    "/ingest",
    tags=["Document Management"],
    summary="Upload and ingest a PDF",
    description="""
Upload a PDF document for RAG processing.

- Only PDF files are accepted.
- Maximum file size: 10 MB.
- The document is processed and stored in the vector database.
- The response contains the document identifier needed by
  retrieval and question-answering endpoints.
""",
    responses={
        400: {"description": "Invalid, empty or unsupported PDF."},
        413: {"description": "PDF exceeds the 10 MB limit."},
        500: {"description": "Document ingestion failed."}
    }
)
async def ingest_document(file: UploadFile = File(...)):
    max_file_size = 10 * 1024 * 1024

    if (
        not file.filename
        or not file.filename.lower().endswith(".pdf")
    ):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are supported"
        )

    temp_path = None

    try:
        file_content = await file.read(max_file_size + 1)

        if not file_content:
            raise HTTPException(
                status_code=400,
                detail="Uploaded PDF is empty"
            )

        if len(file_content) > max_file_size:
            raise HTTPException(
                status_code=413,
                detail="PDF file size cannot exceed 10 MB"
            )

        if not file_content.startswith(b"%PDF-"):
            raise HTTPException(
                status_code=400,
                detail="Invalid PDF file content"
            )

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".pdf"
        ) as temp_file:
            temp_file.write(file_content)
            temp_path = temp_file.name

        result = ingest_pdf(temp_path)

        return {
            "status": "success",
            "filename": file.filename,
            "file_size_mb": round(
                len(file_content) / (1024 * 1024), 2
            ),
            "result": result
        }

    except HTTPException:
        raise

    except Exception as error:
        logger.exception(
            f"Document ingestion failed: {error}"
        )

        raise HTTPException(
            status_code=500,
            detail="Document ingestion failed"
        )

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

        await file.close()


@app.post(
    "/retrieve",
    tags=["Retrieval"],
    summary="Retrieve relevant document chunks",
    description=(
        "Search ChromaDB and rerank relevant chunks "
        "using the CrossEncoder model."
    ),
    responses={
        422: {"description": "Invalid request parameters."},
        500: {"description": "Document retrieval failed."}
    }
)
async def retrieve(request: RetrieveRequest):
    try:
        results = retrieve_documents(
            question=request.question,
            top_k=request.top_k,
            document_id=request.document_id
        )

        return {
            "status": "success",
            "question": request.question,
            "document_id": request.document_id,
            "retrieved_chunks": results,
            "total_chunks": len(results)
        }

    except Exception as error:
        logger.exception(
            f"Retrieval failed: {error}"
        )

        raise HTTPException(
            status_code=500,
            detail="Document retrieval failed"
        )


@app.post(
    "/ask",
    tags=["RAG Question Answering"],
    summary="Ask a question about a document",
    description="""
Ask a natural-language question about an ingested PDF.

The API:
1. Checks Redis for a cached answer.
2. Retrieves relevant chunks from ChromaDB.
3. Reranks the retrieved chunks.
4. Generates an answer using the configured language model.
5. Stores successful answers in Redis.

Rate limit: 10 requests per IP address per 60-second window.
""",
    responses={
        429: {"description": "Rate limit exceeded."},
        500: {"description": "Question answering failed."}
    }
)
async def ask_question(
    request: AskRequest,
    _: None = Depends(check_rate_limit)
):
    try:
        result = await answer_question(
            question=request.question,
            document_id=request.document_id
        )

        return result

    except Exception as error:
        logger.exception(
            f"RAG question answering failed: {error}"
        )

        raise HTTPException(
            status_code=500,
            detail="Question answering failed"
        )

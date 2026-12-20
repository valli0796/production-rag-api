
from fastapi.testclient import TestClient
from app.main import app


client = TestClient(app)


def test_root_endpoint():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["status"] == "success"


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_metrics_endpoint():
    response = client.get("/metrics")

    assert response.status_code == 200

    data = response.json()

    assert "total_requests" in data["metrics"]
    assert "successful_requests" in data["metrics"]
    assert "failed_requests" in data["metrics"]


def test_invalid_ask_request():
    response = client.post(
        "/ask",
        json={
            "question": "Hi",
            "document_id": "test-document"
        }
    )

    assert response.status_code == 422


def test_invalid_retrieve_request():
    response = client.post(
        "/retrieve",
        json={
            "question": "Explain RAG",
            "top_k": 50,
            "document_id": "test-document"
        }
    )

    assert response.status_code == 422


def test_global_exception_handler():
    response = client.get("/test-error")

    assert response.status_code == 404

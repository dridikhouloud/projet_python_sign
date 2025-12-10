# tests/test_api.py
from fastapi.testclient import TestClient
from src.api.main import app

client = TestClient(app)

def test_predict_endpoint():
    with open("tests/sample.jpg", "rb") as img:
        response = client.post(
            "/predict/",
            files={"file": ("test.jpg", img, "image/jpeg")}
        )

    assert response.status_code == 200
    assert "gesture" in response.json()

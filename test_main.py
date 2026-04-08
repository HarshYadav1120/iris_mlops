# test_main.py
from fastapi.testclient import TestClient
from main import app

client = TestClient(app)

def test_root():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {"message": "Iris ML API is running-v2"}

def test_predict():
    response = client.post("/predict", json={"features": [5.1, 3.5, 1.4, 0.2]})
    assert response.status_code == 200
    assert "prediction" in response.json()
    assert response.json()["prediction"] in [0, 1, 2]

def test_predict_setosa():
    # Setosa has small petal length/width — should predict class 0
    response = client.post("/predict", json={"features": [5.1, 3.5, 1.4, 0.2]})
    assert response.json()["prediction"] == 0
import sys
from pathlib import Path

# Make the API module available when tests run from the repository root.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "api"))

from fastapi.testclient import TestClient
from app import app

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_valid_prediction():
    data = {
        "field_area": 1000,
        "crop_type": "Rice",
        "soil_moisture": 30,
        "temperature": 35,
        "humidity": 45,
        "rainfall": 1,
        "wind_speed": 12
    }
    response = client.post("/predict", json=data)
    assert response.status_code == 200
    assert "irrigation_requirement_litres" in response.json()
    assert response.json()["unit"] == "litres"


def test_negative_field_area():
    data = {
        "field_area": -100,
        "crop_type": "Rice",
        "soil_moisture": 30,
        "temperature": 35,
        "humidity": 45,
        "rainfall": 1,
        "wind_speed": 12
    }
    response = client.post("/predict", json=data)
    assert response.status_code == 422


def test_invalid_soil_moisture():
    data = {
        "field_area": 1000,
        "crop_type": "Rice",
        "soil_moisture": 120,
        "temperature": 35,
        "humidity": 45,
        "rainfall": 1,
        "wind_speed": 12
    }
    response = client.post("/predict", json=data)
    assert response.status_code == 422


def test_invalid_crop():
    data = {
        "field_area": 1000,
        "crop_type": "Potato",
        "soil_moisture": 30,
        "temperature": 35,
        "humidity": 45,
        "rainfall": 1,
        "wind_speed": 12
    }
    response = client.post("/predict", json=data)
    assert response.status_code == 400

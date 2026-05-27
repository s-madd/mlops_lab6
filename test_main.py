import pytest
from fastapi.testclient import TestClient
from unittest.mock import MagicMock
import numpy as np 
import main

# Создаем тестового клиента FastAPI
client = TestClient(main.app)

@pytest.fixture(autouse=True)
def mock_ml_model():
    """
    Фикстура, которая подменяет реальные модели заглушками.
    """
    main.model = MagicMock()
    main.model.predict.return_value = np.array([1.0])
    
    main.predict2price = MagicMock()

    main.predict2price.inverse_transform.return_value = np.array([[15000.0]])

def test_predict_endpoint_success():
    """Тест успешного вызова предсказания цены"""
    test_payload = {
        "make": "Kia",
        "model": "Spectra",
        "year": 2009,
        "style": "Sedan",
        "distance": 120000.0,
        "engine_capacity": 1.6,
        "fuel_type": "Petrol",
        "transmission": "Manual"
    }
    
    response = client.post("/predict", json=test_payload)
    
    assert response.status_code == 200
    data = response.json()
    assert "predicted_price" in data
    assert data["predicted_price"] == 15000.0

def test_predict_endpoint_invalid_data():
    """Тест отправки некорректных данных (например, строка вместо года)"""
    bad_payload = {
        "make": "Kia",
        "model": "Spectra",
        "year": "NOT_A_YEAR",  # Ошибка валидации Pydantic
        "style": "Sedan",
        "distance": 120000.0,
        "engine_capacity": 1.6,
        "fuel_type": "Petrol",
        "transmission": "Manual"
    }
    
    response = client.post("/predict", json=bad_payload)
    assert response.status_code == 422  # Unprocessable Entity (ошибка валидации)
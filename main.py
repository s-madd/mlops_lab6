from fastapi import FastAPI, Depends
from pydantic import BaseModel
import pickle
import pandas as pd
import logging
import os
from typing import List, Optional
import uvicorn
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sqlalchemy import create_engine, Column, Integer, String, Float
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, Session

# Настройка логирования
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --- НАСТРОЙКА БАЗЫ ДАННЫХ (Задание №2) ---
# Если переменная окружения DATABASE_URL не задана, используется локальный SQLite (для тестов)
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./local_test.db")

engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

# Модель таблицы в БД для сохранения истории предсказаний
class CarPredictionLog(Base):
    __tablename__ = "prediction_logs"
    
    id = Column(Integer, primary_key=True, index=True)
    make = Column(String)
    model = Column(String)
    year = Column(Integer)
    distance = Column(Float)
    predicted_price = Column(Float)

# Автоматическое создание таблиц при запуске приложения
Base.metadata.create_all(bind=engine)

# Фикстура (зависимость) для получения сессии БД
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
# ------------------------------------------

# Загрузка обученных моделей из файлов .joblib
try:
    with open("cars.joblib", "rb") as f:
        model = pickle.load(f)
    logger.info("Model loaded successfully")
except Exception as e:
    logger.error(f"Error loading model: {e}")

try:
    with open("power.joblib", 'rb') as file:
        predict2price = pickle.load(file)
    logger.info("Power scaler loaded successfully")
except Exception as e:
    logger.error(f"Error loading power scaler: {e}")


# Инициализация FastAPI приложения
app = FastAPI(title="Car Price")


def clear_data(df):
    cat_columns = ['Make', 'Model', 'Style', 'Fuel_type', 'Transmission']
    # handle_unknown='use_encoded_value' защищает сервис от падения, если придет неизвестная модель авто
    ordinal = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
    ordinal.fit(df[cat_columns])
    Ordinal_encoded = ordinal.transform(df[cat_columns])
    df_ordinal = pd.DataFrame(Ordinal_encoded, columns=cat_columns)
    df[cat_columns] = df_ordinal[cat_columns]
    return df

def featurize(dframe):
    """
    Генерация новых признаков на основе входящих данных
    """
    dframe['Distance_by_year'] = dframe['Distance'] / (2022 - dframe['Year'])
    dframe['age'] = 2024 - dframe['Year']
    
    # Захардкоженные значения для разницы объемов двигателя, 
    # чтобы избежать ошибок расчетов на одной строке данных
    dframe['eng_cap_diff'] = 0.2
    dframe['eng_cap_diff_max'] = 1.0
    return dframe

# Pydantic-модель для валидации входящих запросов
class CarFeatures(BaseModel):
    make: str
    model: str
    year: int
    style: str
    distance: float
    engine_capacity: float
    fuel_type: str
    transmission: str

@app.post("/predict", summary="Predict car price")
async def predict(car: CarFeatures, db: Session = Depends(get_db)):
    """
    Предсказывает стоимость автомобиля и логирует запрос в базу данных PostgreSQL
    """
    if model is None or predict2price is None:
        return {"error": "Модели не загружены на сервере. Проверьте файлы .joblib"}

    try:
        # Приведение названий полей к формату, который ожидает модель
        columns_names = ["Make", "Model", "Year", "Style", "Distance", "Engine_capacity", "Fuel_type", "Transmission"]
        input_data = pd.DataFrame([car.dict()])
        input_data.columns = columns_names
        
        # Предобработка и генерация фичей
        featurize_df = featurize(clear_data(input_data))
        
        # Получение предсказания от модели
        predict_val = model.predict(featurize_df)[0]
        
        # Обратное масштабирование целевой переменной в евро
        price = predict2price.inverse_transform(predict_val.reshape(-1, 1))
        final_price = round(float(price[0][0]), 2)
        
        # Сохранение лога предсказания в базу данных
        db_log = CarPredictionLog(
            make=car.make,
            model=car.model,
            year=car.year,
            distance=car.distance,
            predicted_price=final_price
        )
        db.add(db_log)
        db.commit()
        
        return {"predicted_price": final_price}
    
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return {"error": str(e)}
    
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8005)
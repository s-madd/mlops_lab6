import pandas as pd
import numpy as np
import pickle
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OrdinalEncoder, PowerTransformer

print("1. Генерация случайного датасета автомобилей...")
# Создаем фейковый датасет на 100 машин с точно такими же колонками, как в main.py
np.random.seed(42)
n_samples = 100

data = {
    'Make': np.random.choice(['Kia', 'Toyota', 'BMW', 'Hyundai'], n_samples),
    'Model': np.random.choice(['Spectra', 'Camry', 'X5', 'Solaris'], n_samples),
    'Year': np.random.randint(2005, 2022, n_samples),
    'Style': np.random.choice(['Sedan', 'SUV', 'Hatchback'], n_samples),
    'Distance': np.random.exponential(scale=100000, size=n_samples),
    'Engine_capacity': np.random.choice([1.4, 1.6, 2.0, 3.0], n_samples),
    'Fuel_type': np.random.choice(['Petrol', 'Diesel'], n_samples),
    'Transmission': np.random.choice(['Manual', 'Automatic'], n_samples),
}

df = pd.DataFrame(data)

# Генерируем целевую переменную (цену), которая логически зависит от года и пробега
df['Price(euro)'] = (df['Year'] - 2000) * 500 - (df['Distance'] * 0.02) + (df['Engine_capacity'] * 1000)
df['Price(euro)'] = df['Price(euro)'].clip(lower=1000) # Цена не может быть меньше 1000 евро

# Повторяем логику предобработки из лабораторной
print("2. Предобработка данных (Ordinal Encoding)...")
cat_columns = ['Make', 'Model', 'Style', 'Fuel_type', 'Transmission']
ordinal = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
df[cat_columns] = ordinal.fit_transform(df[cat_columns])

# Считаем новые признаки для обучения
df['Distance_by_year'] = df['Distance'] / (2022 - df['Year'])
df['age'] = 2024 - df['Year']
mean_engine_cap = df.groupby('Style')['Engine_capacity'].mean()
df['eng_cap_diff'] = df.apply(lambda row: abs(row['Engine_capacity'] - mean_engine_cap[row['Style']]), axis=1)
max_engine_cap = df.groupby('Style')['Engine_capacity'].max()
df['eng_cap_diff_max'] = df.apply(lambda row: abs(row['Engine_capacity'] - max_engine_cap[row['Style']]), axis=1)

# Выделяем X и y
X = df.drop(columns=['Price(euro)'])
y = df[['Price(euro)']]

print("3. Обучение тарget-скалера (PowerTransformer)...")
# Обучаем скалер для цен, как заложено в твоем проекте
predict2price = PowerTransformer()
y_transformed = predict2price.fit_transform(y)

print("4. Обучение модели LinearRegression...")
model = LinearRegression()
model.fit(X, y_transformed.ravel())

print("5. Сохранение моделей в файлы...")
# Сохраняем файлы, которые так сильно просил main.py
with open("cars.joblib", "wb") as f:
    pickle.dump(model, f)

with open("power.joblib", "wb") as f:
    pickle.dump(predict2price, f)

print("Успешно! Файлы cars.joblib и power.joblib созданы в папке проекта.")
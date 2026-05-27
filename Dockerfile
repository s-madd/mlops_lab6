# Используем легковесный базовый образ Python
FROM python:3.10-slim

# Устанавливаем рабочую директорию внутри контейнера
WORKDIR /fast_app

# Сначала копируем зависимости (для кэширования слоев Docker)
COPY requirements.txt .

# Устанавливаем библиотеки
RUN pip install --no-cache-dir -r requirements.txt

# Копируем все остальные файлы проекта
COPY . .

# Открываем нужный порт
EXPOSE 8005

# Команда для запуска приложения
CMD ["python", "main.py"]
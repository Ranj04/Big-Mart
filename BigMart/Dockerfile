FROM python:3.15-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt
COPY . /app
# Train the model during the build so the image ships with
# models/bigmart_pipeline.joblib (the CSVs are in data/raw/).
RUN python -m src.train_and_save \
    && useradd --create-home --uid 10001 app \
    && chown -R app /app
USER app
# CORS: set ALLOWED_ORIGINS to your frontend origin(s) at run time.
EXPOSE 8000
# Render (and similar hosts) pass the port in $PORT; default to 8000.
CMD ["sh", "-c", "exec uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]

FROM python:3.11-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt
COPY . /app
ENV ALLOWED_ORIGINS="*"
EXPOSE 8000
# Ensure a model exists at build/run time; training happens outside container for speed.
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
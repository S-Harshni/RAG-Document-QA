# CPU-only image of the live service. BM25 retrieval by default (no PyTorch), so it fits a free tier.
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src RAGQA_DENSE=off PORT=8000
WORKDIR /app
COPY requirements-service.txt .
RUN pip install --no-cache-dir -r requirements-service.txt
COPY src ./src
COPY docs ./docs
COPY data ./data
RUN useradd --create-home app
USER app
EXPOSE 8000
CMD ["sh", "-c", "uvicorn ragqa.service.app:app --host 0.0.0.0 --port ${PORT}"]

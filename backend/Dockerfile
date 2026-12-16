FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODELS_CACHE_DIR=/models

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY farmacia ./farmacia

RUN useradd --create-home --uid 1000 app && mkdir -p /models && chown app:app /models
USER app

EXPOSE 8000

# Un solo worker: la memoria InMemorySaver vive dentro del proceso.
CMD ["uvicorn", "farmacia.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]

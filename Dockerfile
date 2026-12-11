FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

# CPU-only torch keeps the image free of multi-GB CUDA wheels ($0-friendly)
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir $(grep -v '^torch' requirements.txt | grep -v '^#' | tr '\n' ' ')

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir -e .

RUN useradd -m observatory && chown -R observatory /app
USER observatory

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD curl -fsS http://localhost:8000/healthz || exit 1
CMD ["uvicorn", "model_observatory.api.app:app", "--host", "0.0.0.0", "--port", "8000"]

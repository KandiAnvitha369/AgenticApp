# ==============================================================================
# Multi-Stage Optimized Dockerfile for SSC CGL RAG Chatbot (Backend API)
#
# LLM: Amazon Bedrock (API calls) | Embeddings: Embedding Microservice
# Stage 1 (builder): Installs Python dependencies into /opt/venv
# Stage 2 (runner) : Minimal, non-root runtime image
# ==============================================================================

# ------------------------------------------------------------------------------
# Stage 1: Build Dependencies
# ------------------------------------------------------------------------------
FROM python:3.12-slim AS builder

WORKDIR /build

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        gcc \
        g++ \
        libffi-dev \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH" \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Strip bytecode caches to keep venv lean
RUN find /opt/venv -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true \
    && find /opt/venv -type f \( -name "*.pyc" -o -name "*.pyo" \) -delete 2>/dev/null || true


# ------------------------------------------------------------------------------
# Stage 2: Final Lean Runtime Image
# ------------------------------------------------------------------------------
FROM python:3.12-slim AS runner

WORKDIR /app

# Runtime shared library needed by faiss-cpu for OpenMP vector search
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    FAISS_PERSIST_DIR=/mnt/efs/faiss_store \
    EMBEDDING_SERVICE_URL=http://localhost:8001 \
    EMBEDDING_DIMS=384 \
    BEDROCK_LLM_MODEL=amazon.nova-lite-v1:0 \
    BUILD_INDEX_ON_STARTUP=false \
    ENV=production

# Non-root system user and group
RUN groupadd -g 10001 appgroup && \
    useradd -u 10001 -g appgroup -s /bin/false -m appuser

# Pre-create writable EFS mount point and temp upload directory
RUN mkdir -p /mnt/efs/faiss_store /app/data && \
    chown -R appuser:appgroup /mnt/efs/faiss_store /app/data

# Copy only the chatbot package source code
COPY --chown=appuser:appgroup src/chatbot/ ./src/chatbot/

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "chatbot.api:app", "--host", "0.0.0.0", "--port", "8000"]

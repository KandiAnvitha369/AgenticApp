# ==============================================================================
# Multi-Stage Optimized Dockerfile for Embedding Microservice
# Uses CPU-only PyTorch wheels (no CUDA bloat) + pre-cached model weights
# ==============================================================================

# ------------------------------------------------------------------------------
# Stage 1: Build Dependencies & Pre-cache Model
# ------------------------------------------------------------------------------
FROM python:3.12-slim AS builder

WORKDIR /build

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH" \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/app/.cache/huggingface

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download the default model into HF_HOME so cold starts are instant & offline-safe
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

# Strip bytecode caches to keep venv lean
RUN find /opt/venv -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true \
    && find /opt/venv -type f \( -name "*.pyc" -o -name "*.pyo" \) -delete 2>/dev/null || true


# ------------------------------------------------------------------------------
# Stage 2: Minimal Non-Root Runtime Image
# ------------------------------------------------------------------------------
FROM python:3.12-slim AS runner

WORKDIR /app

RUN groupadd -g 10001 appgroup && \
    useradd -u 10001 -g appgroup -s /bin/false -m appuser

COPY --from=builder /opt/venv /opt/venv
COPY --from=builder --chown=appuser:appgroup /app/.cache/huggingface /app/.cache/huggingface

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/app/.cache/huggingface \
    HF_HUB_OFFLINE=1 \
    MODEL_NAME=all-MiniLM-L6-v2 \
    PORT=8001

COPY --chown=appuser:appgroup app.py .

USER appuser

EXPOSE 8001

HEALTHCHECK --interval=20s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8001/health')" || exit 1

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8001"]

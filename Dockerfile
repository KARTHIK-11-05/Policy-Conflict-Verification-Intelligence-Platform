# ──────────────────────────────────────────────────────────────────────────────
# Policy Intelligence Platform — Dockerfile
# Uses uv for fast, reproducible installs inside the container.
# ──────────────────────────────────────────────────────────────────────────────
FROM python:3.11-slim AS base

# System dependencies (OCR, PDF processing)
RUN apt-get update && apt-get install -y --no-install-recommends \
        tesseract-ocr \
        poppler-utils \
        libpq-dev \
        curl \
    && rm -rf /var/lib/apt/lists/*

# Install uv
RUN curl -Lsf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.cargo/bin:$PATH"

WORKDIR /app

# ── Dependency layer (cached unless requirements.txt changes) ─────────────────
FROM base AS deps
COPY requirements.txt .
RUN uv venv .venv && \
    uv pip install --python .venv/bin/python --no-cache -r requirements.txt

# ── Final image ────────────────────────────────────────────────────────────────
FROM base AS final
COPY --from=deps /app/.venv /app/.venv

# Make venv python the default
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

COPY . .

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:8000/api/v1/health/ || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]

# ──────────────────────────────────────────────────────────────────────────────
# Makefile — Policy Intelligence Platform
# All commands use uv and the project venv (.venv).
# ──────────────────────────────────────────────────────────────────────────────

VENV      := .venv
PYTHON    := $(VENV)/bin/python
UV        := uv

.PHONY: help setup install dev test lint format typecheck migrate seed \
        docker-up docker-down docker-logs clean

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*##' $(MAKEFILE_LIST) | \
	  awk 'BEGIN {FS = ":.*##"}; {printf "  \033[36m%-20s\033[0m %s\n", $$1, $$2}'

# ── Environment ────────────────────────────────────────────────────────────────
setup:  ## Create venv and install all dependencies via uv
	$(UV) venv $(VENV)
	$(UV) pip install --python $(PYTHON) -r requirements.txt
	@echo "✅  venv ready — activate with: source $(VENV)/bin/activate"

install:  ## (Re)install dependencies without recreating venv
	$(UV) pip install --python $(PYTHON) -r requirements.txt

dev-install:  ## Install dev extras (testing, linting)
	$(UV) pip install --python $(PYTHON) \
	    pytest pytest-asyncio pytest-cov httpx factory-boy \
	    black ruff mypy

# ── Application ────────────────────────────────────────────────────────────────
dev:  ## Run dev server with hot-reload
	$(UV) run uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

worker:  ## Run Celery worker
	$(UV) run celery -A app.core.celery_app worker --loglevel=info -Q default,embeddings,analysis

# ── Database ───────────────────────────────────────────────────────────────────
migrate:  ## Run Alembic migrations
	$(UV) run alembic upgrade head

migrate-gen:  ## Generate new Alembic migration (usage: make migrate-gen msg="your message")
	$(UV) run alembic revision --autogenerate -m "$(msg)"

seed:  ## Seed roles and default admin user
	$(UV) run python scripts/seed_db.py

# ── Testing ────────────────────────────────────────────────────────────────────
test:  ## Run full test suite
	$(UV) run pytest

test-unit:  ## Run unit tests only
	$(UV) run pytest tests/unit -v

test-integration:  ## Run integration tests only
	$(UV) run pytest tests/integration -v

# ── Code Quality ───────────────────────────────────────────────────────────────
lint:  ## Run ruff linter
	$(UV) run ruff check app tests

format:  ## Format code with black
	$(UV) run black app tests

typecheck:  ## Run mypy type checker
	$(UV) run mypy app

# ── Docker ─────────────────────────────────────────────────────────────────────
docker-up:  ## Start all services in background
	docker compose up -d

docker-down:  ## Stop all services
	docker compose down

docker-logs:  ## Tail docker logs
	docker compose logs -f

docker-build:  ## Rebuild Docker image
	docker compose build --no-cache api

# ── Utilities ──────────────────────────────────────────────────────────────────
clean:  ## Remove venv and caches
	rm -rf $(VENV) .mypy_cache .ruff_cache .pytest_cache __pycache__

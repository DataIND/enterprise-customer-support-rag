.DEFAULT_GOAL := help
.PHONY: help install up down logs db test test-integration cov lint format typecheck check seed eval demo clean

COMPOSE ?= docker compose
# Integration tests reset this database; its name must contain "test".
TEST_DATABASE_URL ?= postgresql+psycopg://postgres:postgres@localhost:5432/rag_test

help: ## Show available targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-10s\033[0m %s\n", $$1, $$2}'

install: ## Install the project with dev tools and git hooks
	pip install -e ".[dev]"
	pre-commit install

up: ## Build and start the full stack
	$(COMPOSE) up --build -d

down: ## Stop the stack
	$(COMPOSE) down

logs: ## Follow API and worker logs
	$(COMPOSE) logs -f api worker

db: ## Start only PostgreSQL (for integration tests)
	$(COMPOSE) up -d --wait db

test: ## Run unit tests (integration tests skip without TEST_DATABASE_URL)
	pytest -q

test-integration: db ## Run unit and integration tests against the Compose database
	TEST_DATABASE_URL=$(TEST_DATABASE_URL) pytest -q

cov: db ## Run all tests with coverage (fails under 80%)
	TEST_DATABASE_URL=$(TEST_DATABASE_URL) pytest -q --cov --cov-report=term --cov-fail-under=80

lint: ## Check lint and formatting
	ruff check .
	ruff format --check .

format: ## Fix lint issues and format code
	ruff check --fix .
	ruff format .

typecheck: ## Run mypy
	mypy

check: lint typecheck test-integration ## Run lint, type checks and all tests

seed: ## Load demo tenants and documents (added in Phase 4)
	@test -f scripts/seed_demo.py || { echo "scripts/seed_demo.py is not added yet (Phase 4)."; exit 1; }
	python scripts/seed_demo.py

eval: ## Run the Ragas evaluation (added in Phase 5)
	@test -f eval/run_ragas.py || { echo "eval/run_ragas.py is not added yet (Phase 5)."; exit 1; }
	python -m eval.run_ragas

demo: up seed ## Start the stack and load demo data

clean: ## Remove caches and build files
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov build dist *.egg-info

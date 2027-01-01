.DEFAULT_GOAL := help
.PHONY: help install up down logs db test test-integration cov lint format typecheck check seed ui playground eval eval-retrieval eval-gate eval-record-gate demo clean

COMPOSE ?= docker compose
# Integration tests reset this database; its name must contain "test".
TEST_DATABASE_URL ?= postgresql+psycopg://postgres:postgres@localhost:5432/rag_test

help: ## Show available targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

install: ## Install the project with dev tools, the UI and git hooks
	pip install -e ".[dev]" -r ui/requirements.txt
	pre-commit install

up: ## Build and start the full stack
	$(COMPOSE) up --build -d

down: ## Stop the stack
	$(COMPOSE) down

logs: ## Follow API, worker and UI logs
	$(COMPOSE) logs -f api worker ui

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

seed: ## Upload the demo documents to the demo tenants and wait for ingestion
	python -m scripts.seed_demo

ui: ## Run the Streamlit UI locally against the API on localhost:8000
	python -m streamlit run ui/streamlit_app.py

playground: ## Also start Open WebUI (chat with the raw models, no RAG) on :3000
	$(COMPOSE) --profile playground up -d open-webui

eval-retrieval: ## Score retrieval and the abstain threshold on the golden set (no LLM)
	python -m eval.retrieval

eval-gate: ## Retrieval evaluation that fails below the floors in eval/gate.json (as in CI)
	python -m eval.retrieval --gate eval/gate.json

eval-record-gate: ## Record eval/gate.json floors from a run; commit it after a reviewed change
	python -m eval.retrieval --write-gate eval/gate.json

eval: ## Run the full chain on the golden set and score answers with Ragas
	python -m eval.run_ragas

demo: up seed ## Start the stack, load demo data, then open http://localhost:8501

clean: ## Remove caches and build files
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov build dist *.egg-info

.DEFAULT_GOAL := help
VENV := .venv
BIN  := $(VENV)/bin

.PHONY: help install format lint typecheck imports test cov check docs docs-build dictionaries clean

help: ## Show this help
	@grep -E '^[a-z]+:.*## ' $(MAKEFILE_LIST) | awk -F ':.*## ' '{printf "  \033[36m%-10s\033[0m %s\n", $$1, $$2}'

install: ## Create the virtualenv, install smolbrain (editable) and the git hooks
	python3 -m venv $(VENV)
	$(BIN)/pip install --upgrade pip
	$(BIN)/pip install -e ".[dev,plot]"
	-$(BIN)/pre-commit install

format: ## Format the code
	$(BIN)/ruff format src tests
	$(BIN)/ruff check --fix src tests

lint: ## Check style and common bugs
	$(BIN)/ruff format --check src tests
	$(BIN)/ruff check src tests

typecheck: ## Check types (strict)
	$(BIN)/mypy

imports: ## Check the layered architecture
	$(BIN)/lint-imports

test: ## Run the tests
	$(BIN)/pytest

cov: ## Run the tests with coverage
	$(BIN)/pytest --cov --cov-report=term-missing

check: lint typecheck imports test ## Everything CI runs

dictionaries: ## Write both dictionaries from docs/make_dictionaries.py
	$(BIN)/python docs/make_dictionaries.py

docs: ## Preview the book locally (VitePress)
	cd docs && npm install && npm run dev

docs-build: ## Build the book, failing on dead links
	cd docs && npm ci && npm run build

clean: ## Remove caches and build artifacts
	rm -rf build dist .pytest_cache .mypy_cache .ruff_cache .import_linter_cache .coverage htmlcov
	find . -type d -name __pycache__ -prune -exec rm -rf {} +

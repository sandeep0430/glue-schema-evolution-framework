.DEFAULT_GOAL := help
SHELL := /bin/bash
PY ?= python3
DATASETS := billing_transactions crm_accounts web_events inventory_snapshots support_tickets

.PHONY: help setup seed demo test lint bench screenshots clean all

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

setup: ## Install the package and its development extras
	$(PY) -m pip install -e ".[dev]"

seed: ## Generate the five demo source feeds under seeds/batches
	schema-guard seed --rows 2000 --batches 10

demo: seed ## Register every contract, ingest the billing story, then amend and replay
	@rm -rf warehouse
	@for ds in $(DATASETS); do schema-guard register --dataset $$ds --overwrite >/dev/null; done
	@echo "== ingesting billing_transactions batches 1 to 10 =="
	-schema-guard ingest --dataset billing_transactions --all
	@echo
	@echo "== quarantine queue =="
	schema-guard quarantine summary --dataset billing_transactions
	@echo
	@echo "== replay before any contract amendment =="
	schema-guard replay --dataset billing_transactions
	@echo
	@echo "== amend the contract so the dropped column is allowed =="
	schema-guard amend --dataset billing_transactions --field payment_method \
		--clear-downstream-reports --note "payment mix report retired, ticket DATA-812"
	@echo
	@echo "== replay again =="
	schema-guard replay --dataset billing_transactions
	@echo
	schema-guard ddl --dataset billing_transactions >/dev/null
	@echo "wrote artifacts/billing_transactions.snowflake.sql"
	schema-guard status

test: ## Run the test suite with coverage
	$(PY) -m pytest --cov=src/schema_guard --cov-report=term

lint: ## Run ruff
	ruff check src tests benchmark scripts
	ruff format --check src tests benchmark scripts

bench: ## Run the ingest benchmark and render the results chart
	$(PY) benchmark/run_benchmark.py
	$(PY) benchmark/plot_results.py

screenshots: ## Regenerate every PNG in docs/screenshots
	$(PY) scripts/make_screenshots.py

clean: ## Remove generated data, contracts, artifacts and caches
	rm -rf warehouse seeds/batches artifacts/*.sql artifacts/*.html contracts/*/ \
		.pytest_cache .coverage htmlcov **/__pycache__

all: setup seed test bench screenshots ## Everything, in order

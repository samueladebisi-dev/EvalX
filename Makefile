.PHONY: install lint format test cov demo serve docker gate

install:
	pip install -e ".[dev]"

lint:
	ruff check src tests
	ruff format --check src tests

format:
	ruff format src tests
	ruff check --fix src tests

test:
	pytest

cov:
	pytest --cov=evalx --cov-report=term-missing

demo:
	evalx demo

serve:
	evalx serve --reload

docker:
	docker compose up --build

# Example release gate: compare two offline runs and fail on a regression
gate:
	evalx eval examples/datasets/acme_support_eval.jsonl --target demo:v1.1 --app acme-support --version v1.1 --name baseline
	evalx eval examples/datasets/acme_support_eval.jsonl --target demo:v1.2 --app acme-support --version v1.2 --name candidate
	evalx gate baseline candidate

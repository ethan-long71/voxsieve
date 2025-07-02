.PHONY: install lint format type test cov check clean

install:
	pip install -e ".[dev]"

lint:
	ruff check .

format:
	black .
	ruff check --fix .

type:
	mypy

test:
	pytest

cov:
	pytest --cov=voxsieve --cov-report=term-missing

check: lint type test

clean:
	rm -rf build dist *.egg-info .pytest_cache .mypy_cache .ruff_cache
	find . -type d -name __pycache__ -exec rm -rf {} +

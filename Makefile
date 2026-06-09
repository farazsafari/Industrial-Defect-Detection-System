.PHONY: setup download-data validate-data test lint benchmark serve clean

PYTHON ?= python3

setup:
	$(PYTHON) -m venv .venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install -e ".[dev]"

download-data:
	.venv/bin/python scripts/download_mvtec.py --accept-license --categories bottle cable tile transistor

validate-data:
	.venv/bin/idd validate-data --root data/mvtec

test:
	.venv/bin/pytest --cov=industrial_defect_detection --cov-report=term-missing

lint:
	.venv/bin/ruff check .
	.venv/bin/ruff format --check .

benchmark:
	.venv/bin/idd benchmark --config configs/benchmark.yaml

serve:
	.venv/bin/idd serve --artifact artifacts/patchcore/bottle

clean:
	rm -rf .pytest_cache .ruff_cache .coverage htmlcov build dist src/*.egg-info
	find src scripts tests -type d -name __pycache__ -prune -exec rm -rf {} +

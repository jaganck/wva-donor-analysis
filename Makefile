# Common tasks. Run `make help` to list them.
PYTHON ?= python
SRC := src tests notebooks

.DEFAULT_GOAL := help
.PHONY: help install install-dev lint format typecheck test test-fast cov check \
        sample-data sample-run run run-cached figures notebook clean

help:  ## list the available targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | \
	  awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

install:  ## install the pinned runtime packages and the project
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install --no-deps -e .

install-dev:  ## install everything needed to develop and test
	$(PYTHON) -m pip install -r requirements-dev.txt
	$(PYTHON) -m pip install --no-deps -e .
	pre-commit install

lint:  ## check code style with ruff
	ruff check $(SRC)
	ruff format --check $(SRC)

format:  ## auto fix style with ruff
	ruff check --fix $(SRC)
	ruff format $(SRC)

typecheck:  ## static type checks with mypy
	mypy

test:  ## run the full test suite
	$(PYTHON) -m pytest

test-fast:  ## skip the slow end to end tests
	$(PYTHON) -m pytest -m "not slow"

cov:  ## tests with a coverage report
	$(PYTHON) -m pytest --cov --cov-report=term --cov-report=xml

check: lint typecheck cov  ## everything CI runs

sample-data:  ## rebuild the made up sample in data/sample
	$(PYTHON) -m wva_donors.synthetic --out data/sample

sample-run:  ## run the whole pipeline on the made up sample (writes to build/sample)
	$(PYTHON) -m wva_donors --sample

run:  ## full run on the real extracts in data/raw (writes to outputs/)
	$(PYTHON) -m wva_donors

run-cached:  ## rerun on the cleaned csvs from the last run
	$(PYTHON) -m wva_donors --use-clean

figures:  ## redraw the README lift chart from outputs/metrics.json
	$(PYTHON) -m wva_donors.report --metrics outputs/metrics.json

notebook:  ## execute the walkthrough notebook in place
	$(PYTHON) -c "import nbformat; from nbclient import NotebookClient; \
	  nb = nbformat.read('notebooks/walkthrough.ipynb', as_version=4); \
	  NotebookClient(nb, timeout=600, resources={'metadata': {'path': 'notebooks'}}).execute(); \
	  nbformat.write(nb, 'notebooks/walkthrough.ipynb')"

clean:  ## remove generated files (keeps outputs/ and data/sample)
	rm -rf build .pytest_cache .mypy_cache .ruff_cache .coverage coverage.xml htmlcov
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
	find data/clean -type f ! -name .gitkeep -delete

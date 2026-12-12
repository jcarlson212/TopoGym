# Everyday commands. `make help` lists them.
#
# Works in any Python >= 3.10 environment. `make setup` creates ./.venv
# (with uv if it is installed, else python -m venv) and installs the
# package in editable mode with every development extra and the git
# hooks; the other targets use ./.venv when it exists.

PY ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)

.PHONY: help setup test test-fast test-missions lint format typecheck docs docs-serve \
        check bench-status bench-fetch clean

help:  ## list targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  make %-14s %s\n", $$1, $$2}'

setup:  ## create .venv, install topogym[dev] editable, install git hooks
	@if command -v uv >/dev/null 2>&1; then \
		uv venv --allow-existing .venv && uv pip install --python .venv/bin/python -e ".[dev]"; \
	else \
		python3 -m venv .venv && .venv/bin/python -m pip install -U pip && .venv/bin/python -m pip install -e ".[dev]"; \
	fi
	.venv/bin/pre-commit install --install-hooks
	@echo "ready: run 'make test-fast' for a quick check, 'make help' for the rest"

test:  ## the full suite on every core (what pre-push and CI run)
	$(PY) -m pytest -q -n auto

test-fast:  ## the suite without tests marked slow (a quick local loop)
	$(PY) -m pytest -q -n auto -m "not slow"

test-missions:  ## only the 2DContinuousMissions suite
	$(PY) -m pytest -q -n auto tests/missions

lint:  ## ruff
	$(PY) -m ruff check .

format:  ## ruff autofix (imports, upgrades, simple fixes)
	$(PY) -m ruff check . --fix

typecheck:  ## mypy over the package (strict on the public API; see pyproject)
	$(PY) -m mypy

check: lint typecheck test  ## everything CI checks, locally

docs:  ## build the website into site/ (fails on broken links)
	$(PY) -m mkdocs build --strict

docs-serve:  ## preview the website at http://127.0.0.1:8000
	$(PY) -m mkdocs serve

bench-status:  ## which benchmark raw outputs are local, published or stale
	$(PY) scripts/benchmarks/artifacts.py status

bench-fetch:  ## download + verify + unpack every study's raw output
	$(PY) scripts/benchmarks/artifacts.py fetch --all

clean:  ## remove build, cache and site output
	rm -rf build dist site .pytest_cache .ruff_cache .mypy_cache *.egg-info

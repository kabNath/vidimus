.PHONY: help install dev check test test-quick test-cov lint format format-check typecheck verifier package dco clean build publish-test publish docs-serve ci

PYTHON ?= python
PIP    ?= pip

help:
	@echo "Vidimus — common developer targets"
	@echo ""
	@echo "  make install      Install package in current environment"
	@echo "  make dev          Install package + dev dependencies + pre-commit hooks"
	@echo "  make check        Run every check CI runs, on this platform and Python only"
	@echo "  make test         Run the full test suite"
	@echo "  make lint         Run ruff lint checks"
	@echo "  make format       Auto-format code with ruff"
	@echo "  make typecheck    Run mypy"
	@echo "  make verifier     Run the independent verifier's tests (needs Node.js)"
	@echo "  make package      Build the package in a temporary directory and validate it"
	@echo "  make dco          Check the sign-off of the commits not yet on origin/main"
	@echo "  make clean        Remove build artifacts and caches"
	@echo "  make build        Build sdist + wheel"
	@echo "  make publish      Explain how releases are published (nothing is uploaded from here)"

install:
	$(PIP) install -e .

dev:
	$(PIP) install -e ".[dev]"
	pre-commit install

# The commands of .github/workflows/ci.yml, in the same order (tests/test_governance.py keeps the two in step).
# It covers ONE platform and ONE Python version; the matrix in CI is what covers the others.
check: lint format-check typecheck verifier test-cov package
	@echo "All local checks passed ($$($(PYTHON) --version), this platform only)."

test:
	$(PYTHON) -m pytest tests/ -v

test-quick:
	$(PYTHON) -m pytest tests/ -q

test-cov:
	$(PYTHON) -m pytest --cov=vidimus --cov-report=xml --cov-report=term-missing

lint:
	$(PYTHON) -m ruff check src tests

format-check:
	$(PYTHON) -m ruff format --check src tests

format:
	$(PYTHON) -m ruff format src tests
	$(PYTHON) -m ruff check --fix src tests

typecheck:
	$(PYTHON) -m mypy src/vidimus

verifier:
	node verifier/test.mjs

package:
	@out=$$(mktemp -d) && trap 'rm -rf "$$out"' EXIT && $(PYTHON) -m build --outdir "$$out" && $(PYTHON) -m twine check --strict "$$out"/*

dco:
	$(PYTHON) scripts/check_dco.py --base origin/main --head HEAD

clean:
	rm -rf build/ dist/ *.egg-info src/*.egg-info
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete

build: clean
	$(PYTHON) -m build

# Uploading from a laptop would bypass the approval of the publication environments.
publish publish-test:
	@echo "Nothing is uploaded from here. Releases go through .github/workflows/release.yml (Trusted Publishing),"
	@echo "which waits for approval: rehearse with 'target: testpypi', publish by pushing the version's tag."
	@exit 1

docs-serve:
	@echo "Docs site: not yet implemented. See docs/quickstart.md."

ci: check

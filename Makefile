# Makefile
#
# Every target exports the reproducibility environment before doing anything.
# PYTHONHASHSEED has to be set before the interpreter starts, which is why it
# lives here rather than inside a Python module.

SHELL := /bin/bash
PYTHON ?= python3

export PYTHONHASHSEED := 0
export SOURCE_DATE_EPOCH := 1735689600

.DEFAULT_GOAL := check
.PHONY: check test figures clean install docker help

help:
	@echo "make check     run the test suite"
	@echo "make test      pytest"
	@echo "make figures   rebuild the figures into outputs/figures/"
	@echo "make docker    build the analysis container and run the tests inside it"
	@echo "make install   editable install of provclose plus the pinned stack"

check: test

test:
	$(PYTHON) -m pytest -q

figures:
	$(PYTHON) scripts/make_figures.py

install:
	$(PYTHON) -m pip install -r requirements.lock
	$(PYTHON) -m pip install -e .

docker:
	docker build -t leakage-benchmarks .
	docker run --rm leakage-benchmarks

clean:
	rm -rf .pytest_cache **/__pycache__

# Makefile
#
# Every target exports the reproducibility environment before doing anything.
# PYTHONHASHSEED has to be set before the interpreter starts, which is why it
# lives here and in paper/build.sh rather than inside a Python module.

SHELL := /bin/bash
PYTHON ?= python3

export PYTHONHASHSEED := 0
export SOURCE_DATE_EPOCH := 1735689600

.DEFAULT_GOAL := check
.PHONY: check test lint paper figures numbers arxiv clean install docker help

help:
	@echo "make check     tests, then the style linter"
	@echo "make test      pytest"
	@echo "make lint      style_lint.py against paper/*.tex"
	@echo "make numbers   regenerate paper/generated/numbers.tex from the manifest"
	@echo "make paper     paper/build.sh"
	@echo "make figures   scripts/make_figures.py"
	@echo "make arxiv     clean-room compile, then arxiv_submission.tar.gz"
	@echo "make docker    build the analysis container and run the tests inside it"
	@echo "make install   editable install of provclose plus the pinned stack"

check: test lint

test:
	$(PYTHON) -m pytest -q

lint:
	$(PYTHON) scripts/style_lint.py

numbers:
	$(PYTHON) scripts/emit_numbers.py

paper:
	./paper/build.sh

figures:
	$(PYTHON) scripts/make_figures.py

# Compiles in a fresh TeX Live container, then rehearses the submission by
# extracting the archive and building it the way arXiv does.
arxiv:
	./scripts/build_arxiv.sh

install:
	$(PYTHON) -m pip install -r requirements.lock
	$(PYTHON) -m pip install -e .

docker:
	docker build -t leakage-benchmarks:phase1 .
	docker run --rm leakage-benchmarks:phase1

clean:
	rm -rf .pytest_cache **/__pycache__ paper/main.aux paper/main.log \
	       paper/main.out paper/main.fls paper/main.fdb_latexmk paper/main.bbl \
	       paper/main.blg paper/main.synctex.gz

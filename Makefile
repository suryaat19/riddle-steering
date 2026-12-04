.PHONY: help install install-dev test lint smoke traces batch native clean

CONFIG ?= configs/telugu.yaml
export PYTHONPATH := $(CURDIR)/src:$(PYTHONPATH)

help:
	@echo "make install       install runtime dependencies (see README for torch on Pascal)"
	@echo "make install-dev   install with test and lint extras"
	@echo "make test          run the unit tests (no GPU needed)"
	@echo "make lint          ruff check"
	@echo "make smoke         tiny end-to-end run with a 1.5B model"
	@echo "make stage1 CONFIG=configs/telugu.yaml   (also stage2..stage5, all)"
	@echo "make traces [VARIANT=both] [LANGS=\"telugu hindi\"]   stage 1 for every language first"
	@echo "make batch  [VARIANT=..] [STAGES=\"2 3 4 5\"] [LANGS=..]   stage by stage over languages"
	@echo "make native [STAGES=\"1\"] [LANGS=..]   native-reasoning runs (default: all)"
	@echo "make clean         remove caches, keep run outputs"

install:
	pip install -r requirements.txt

install-dev:
	pip install -e ".[dev]"

test:
	python -m pytest tests/

lint:
	ruff check src scripts tests

smoke:
	./scripts/run_all.sh configs/smoke.yaml

stage1:
	python scripts/01_generate.py --config $(CONFIG)

stage2:
	python scripts/02_annotate.py --config $(CONFIG)

stage3:
	python scripts/03_extract.py --config $(CONFIG)

stage4:
	python scripts/04_steer.py --config $(CONFIG)

stage5:
	python scripts/05_analyze.py --config $(CONFIG)

all:
	./scripts/run_all.sh $(CONFIG)

traces:
	./scripts/run_batch.sh --stages 1 --variant $(or $(VARIANT),default) $(LANGS)

batch:
	./scripts/run_batch.sh --stages "$(or $(STAGES),1 2 3 4 5)" --variant $(or $(VARIANT),default) $(LANGS)

native:
	./scripts/run_batch.sh --stages "$(or $(STAGES),1 2 3 4 5)" --variant native $(LANGS)

clean:
	rm -rf .pytest_cache .ruff_cache **/__pycache__ src/**/__pycache__
	find . -name "*.pyc" -delete

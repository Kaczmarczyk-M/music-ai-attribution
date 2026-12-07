# Komendy części B. Wszystko idzie przez uv run, czyli w venv zgodnym z uv.lock.
# Dodatkowe argumenty przez ARGS, np. make check-determinism ARGS="--device cuda --real-model"
# Lista celów: make help

UV ?= uv
RUN := $(UV) run
ARGS ?=
BASE_QUEUE ?= configs/runs/base.json
QUEUE ?= $(BASE_QUEUE)
SPEC ?=
RUN_ID ?= base
PIECES ?=
OUT ?= data/interim/generated.npy
PIECES_ARG := $(if $(PIECES),--pieces $(PIECES),)

.DEFAULT_GOAL := help
.PHONY: help setup test test-gpu cov lint format check-config download prepare stats check-determinism \
	train-base queue train logp generate

help: ## lista celów
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-18s %s\n", $$1, $$2}'

setup: ## venv zgodny z uv.lock
	$(UV) sync --locked

test: ## testy na CPU, bez testów z markerem gpu
	$(RUN) pytest -m "not gpu" $(ARGS)

test-gpu: ## testy CUDA. Na wspólnej karcie: flock ~/code/siwy/scratch/gpu.lock make test-gpu
	$(RUN) pytest -m gpu $(ARGS)

cov: ## testy z pokryciem pakietu partb, bez testów z markerem gpu
	$(RUN) pytest -m "not gpu" --cov=partb --cov-report=term-missing $(ARGS)

lint: ## ruff check, ruff format --check i sprawdzenie plików w configs
	$(RUN) ruff check src tests
	$(RUN) ruff format --check src tests
	$(RUN) python -m partb check-config

format: ## formatowanie kodu i sortowanie importów
	$(RUN) ruff format src tests
	$(RUN) ruff check --select I --fix src tests

check-config: ## sprawdza experiment.toml i wszystkie configs/runs/*.json
	$(RUN) python -m partb check-config $(ARGS)

download: ## pobiera dane, np. ARGS="--only lakh_clean_midi"
	$(RUN) python -m partb download $(ARGS)

prepare: ## tworzy data/processed
	$(RUN) python -m partb prepare $(ARGS)

stats: ## długości utworów w tokenach
	$(RUN) python -m partb stats $(ARGS)

check-determinism: ## dwa krótkie treningi w osobnych procesach
	$(RUN) python -m partb check-determinism $(ARGS)

train-base: ## kolejka z configs/runs/base.json
	$(RUN) python -m partb queue $(BASE_QUEUE) $(PIECES_ARG) $(ARGS)

queue: ## kolejka z pliku QUEUE=..., opcjonalnie PIECES=...
	$(RUN) python -m partb queue $(QUEUE) $(PIECES_ARG) $(ARGS)

train: ## jeden przebieg: SPEC=plik.json, opcjonalnie PIECES=...
	@test -n "$(SPEC)" || { echo "Podaj SPEC=plik.json" >&2; exit 2; }
	$(RUN) python -m partb train --spec $(SPEC) $(PIECES_ARG) $(ARGS)

logp: ## log p utworów: RUN_ID=base PIECES=utwory.npy
	@test -n "$(RUN_ID)" -a -n "$(PIECES)" || { echo "Podaj RUN_ID=... i PIECES=..." >&2; exit 2; }
	$(RUN) python -m partb logp --run $(RUN_ID) --pieces $(PIECES) $(ARGS)

generate: ## 100 utworów od BOS: RUN_ID=base OUT=data/interim/generated.npy
	$(RUN) python -m partb generate --run $(RUN_ID) --out $(OUT) $(ARGS)

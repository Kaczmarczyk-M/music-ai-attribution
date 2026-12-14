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
GENERATED ?= data/interim/generated.npy
B0_RAW ?= data/raw/dattri_benchmark
B0_BENCH ?= data/interim/b0/bench
B0_RUNS ?= data/interim/b0/runs
B0_METHOD ?= GradCos
B0_PROJECTION ?= identity
B0 := $(UV) run --project tools/b0 --locked python -m b0

.DEFAULT_GOAL := help
.PHONY: help setup test test-gpu cov lint format check-config download prepare stats check-determinism \
	train-base queue train logp generate pieces queues-baseline queues-top20 gate b3 ngram gradcos clamp3 \
	audit collapse verdict verdict-all b0-prepare b0-run b0-report test-tools

help: ## lista celów
	@grep -E '^[a-z0-9-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-18s %s\n", $$1, $$2}'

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

pieces: ## B1: wybór 30 utworów do results/b1/pieces.json
	$(RUN) python -m partb pieces $(ARGS)

queues-baseline: ## kolejki configs/runs/random.json, seed1.json i gate.json
	$(RUN) python -m partb queues baseline $(ARGS)

queues-top20: ## kolejka configs/runs/top20.json, utwór po utworze: gradcos, clamp3, ngram
	$(RUN) python -m partb queues top20 $(ARGS)

gate: ## gate przed B1 na GPU, wynik w results/gate/effect.json
	$(RUN) python -m partb gate --pieces $(GENERATED) $(ARGS)

b3: ## B3: flaga kopii utworów, wynik w results/b3
	$(RUN) python -m partb b3 $(ARGS)

ngram: ## B1: metoda ngram na CPU, wynik w results/b1/ngram
	$(RUN) python -m partb ngram $(ARGS)

gradcos: ## B1: GradCos i GradDot na GPU, wynik w results/b1/gradcos i graddot
	$(RUN) python -m partb gradcos $(ARGS)

clamp3: ## B1: embeddingi CLaMP 3 przez tools/clamp3, wynik w results/b1/clamp3
	$(RUN) python -m partb clamp3 $(ARGS)

audit: ## B1: skopiowane źródła w top-20 i huby list, wynik w results/b1/audit.json
	$(RUN) python -m partb audit $(ARGS)

collapse: ## B1: diagnostyka collapse z ARIA dla macierzy scores.npy, wynik w results/b1/collapse.json
	$(RUN) python -m partb collapse $(ARGS)

verdict: ## krok 19: ranking gradcos i ngram, bootstrap i swoistość, wynik w results/b2/verdict.json
	$(RUN) python -m partb verdict $(ARGS)

verdict-all: ## krok 19 z clamp3 jako opis, wynik w results/b2/verdict_with_clamp3.json
	$(RUN) python -m partb verdict --methods gradcos clamp3 ngram --out results/b2/verdict_with_clamp3.json $(ARGS)

b0-prepare: ## B0: katalog benchmarku dattri z data/raw/dattri_benchmark
	$(B0) prepare --raw $(B0_RAW) --bench $(B0_BENCH) $(ARGS)

b0-run: ## B0: jeden przebieg, B0_METHOD=GradCos|GradDot B0_PROJECTION=identity|default
	$(B0) run --bench $(B0_BENCH) --out-dir $(B0_RUNS) --method $(B0_METHOD) --projection $(B0_PROJECTION) \
		--train-batch-size 32 --test-batch-size 32 $(ARGS)

b0-report: ## B0: zbiera przebiegi do results/b0/b0.json
	$(B0) report --runs $(B0_RUNS) --bench $(B0_BENCH) --out results/b0/b0.json $(ARGS)

test-tools: ## testy narzędzi tools/clamp3 i tools/b0, każde we własnym venv
	cd tools/clamp3 && $(UV) run --locked pytest -q $(ARGS)
	cd tools/b0 && $(UV) run --locked pytest -q $(ARGS)

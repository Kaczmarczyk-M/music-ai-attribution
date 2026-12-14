# Część A (x5/). Część B ma własny Makefile w partB/.
# Dane: data/FakeMusicCaps albo X5_DATA_ROOT=<katalog z podkatalogami klas> (data/README.md).
PY      ?= .venv/bin/python
DEVICE  ?= mps
YT      := results/osoba2/audio_win5s_from2.5s_yt.npy

.PHONY: help setup test test-fast lint a1 a1-codec-cache a1-train a1-codec-check a1-profiles a1-mass a1-interventions a1-table

help:  ## lista celów
	@grep -E '^[a-z0-9-]+:.*## ' $(MAKEFILE_LIST) | sed 's/:.*## /\t/'

setup:  ## .venv z requirements.txt (Python 3.14) + narzędzia do testów
	python3.14 -m venv .venv
	$(PY) -m pip install -r requirements.txt pytest ruff captum

test:  ## wszystkie testy części A (CPU, kilka minut; kodeki wymagają ffmpeg)
	$(PY) -m pytest

test-fast:  ## testy bez treningu na danych syntetycznych
	$(PY) -m pytest --deselect tests/test_train_detector.py

lint:  ## ruff (konfiguracja w pyproject.toml)
	$(PY) -m ruff check x5 tests scripts

# ---------------------------------------------------------------- A1, w kolejności (python -m x5.a1 --help)
a1-codec-cache:  ## fake'i przez kodek YouTube → results/osoba2/*_yt.npy (~12 min na 8 rdzeniach)
	$(PY) -m x5.a1 codec-cache --jobs 8

a1-train:  ## D1 i D3 na fake'ach po kodeku (~20 + ~40 min na MPS)
	$(PY) -u -m x5.train_detector --detector D1 --device $(DEVICE) --tag yt --audio-cache $(YT) --fp-cache ""
	$(PY) -u -m x5.train_detector --detector D3 --device $(DEVICE) --tag yt --audio-cache $(YT) --fp-cache ""

a1-codec-check:  ## detektory na fake'ach czystych i po kodeku, kontrast pików po kodeku
	$(PY) -m x5.a1 codec-check --device $(DEVICE)

a1-profiles:  ## mapy 4 metod dla D1_cnn_yt i D3_resnet18_yt, DeepLIFT dla D1_cnn, kontrola wag losowych
	$(PY) -m x5.a1 profiles --detectors D1_cnn --methods DeepLIFT --device $(DEVICE)
	$(PY) -m x5.a1 profiles --detectors D1_cnn_yt D3_resnet18_yt --device $(DEVICE)

a1-mass:  ## test masy na wspólnej siatce (CPU, ~1 min)
	$(PY) -m x5.a1 mass

a1-interventions:  ## notch, przesunięty notch, kodeki, prędkość na 50 klipach testu na klasę
	$(PY) -m x5.a1 interventions --device $(DEVICE)

a1-table:  ## różnica różnic dla notcha i tabela A1
	$(PY) -m x5.a1 notch-did
	$(PY) -m x5.a1 table

a1: a1-codec-cache a1-train a1-codec-check a1-profiles a1-mass a1-interventions a1-table  ## cały potok A1

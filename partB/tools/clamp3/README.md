# narzędzie CLaMP 3 dla części B

Liczy globalne embeddingi symboliczne CLaMP 3 dla plików MIDI. To osobny projekt uv, bo CLaMP 3
wymaga transformers 4.40.0 i numpy 1.26.4, a tych pakietów nie ma w środowisku `partB/`.
Komenda `python -m partb clamp3`, czyli moduł `partb.analysis.clamp3_embed`, woła to narzędzie
jako podproces. Samodzielnie uruchamia się je głównie do sprawdzenia instalacji.

## co jest potrzebne

Pliki w `partB/data/raw/clamp3/`, pobrane przez `make download` w `partB/`:

- `clamp3-9016d2b0c8d12d1aa79c2e0ab201e6822bdc83a8.tar.gz`: kod CLaMP 3 przy tym commicie, licencja MIT
- `weights/weights_clamp3_c2_h_size_768_..._p_length_512.pth`: wagi C2, 2,5 GB.
  README CLaMP 3 poleca wersję C2 do MIDI i nut, SAAS do audio.
- `xlm-roberta-base/`: config.json, model.safetensors i tokenizer modelu tekstowego, 1,1 GB

Sieć potrzebna jest tylko do `uv sync`. Wagi czytam z dysku, transformers działa
z `HF_HUB_OFFLINE=1`.

## instalacja

Na serwerze GPU najpierw `export PATH=$HOME/.local/bin:$PATH`.

```sh
cd partB/tools/clamp3
uv sync --locked
uv run --locked python -m clamp3_tool setup --archive ../../data/raw/clamp3/clamp3-9016d2b0c8d12d1aa79c2e0ab201e6822bdc83a8.tar.gz
```

`setup` rozpakowuje archiwum do `third_party/clamp3-<commit>/`. Katalog jest w `.gitignore`.
Drugie wywołanie nic nie zmienia. Plik `third_party/clamp3-<commit>/.archive_sha256` pamięta
hash archiwum, więc katalog z innego archiwum daje błąd zamiast cichej podmiany.
torch 2.15.0 na Linuksie idzie z indeksu PyTorch cu134, jak w `partB/`.

## użycie przez partB

```sh
cd partB
flock ~/code/siwy/scratch/gpu.lock make clamp3 ARGS="--device cuda"
```

Komenda dekoduje tokeny do MIDI, zapisuje listę plików, woła `setup` i `embed` tego narzędzia
przez `uv run --project tools/clamp3 --locked`, a potem liczy cosinusy. Opis wyników jest
w `partB/README.md`, część B1, a opcje pokazuje `uv run python -m partb clamp3 --help`.

## komendy

- `python -m clamp3_tool setup --archive A`: rozpakowanie kodu.
- `python -m clamp3_tool mtf --list L --output-dir D`: teksty MTF plików z listy, do podglądu.
- `python -m clamp3_tool embed --list L --output E.npy --weights W --text-model T --device auto`:
  macierz float32 [N, 768] w kolejności listy L, jedna ścieżka MIDI na linię. Obok powstaje E.json
  z commitem CLaMP 3, sha256 wag, epoką checkpointu, wersjami pakietów, czasami i liczbą łatek.

Błąd dowolnego pliku przerywa `embed` z kodem 1. Oficjalny skrypt w takiej sytuacji tylko
wypisuje komunikat i pomija plik.

## co dokładnie robi embed

Wszystko przez oficjalny kod z `third_party`, bez zmian w nim:

1. MIDI na MTF: `load_midi` z `preprocessing/midi/batch_midi2mtf.py` z `m3_compatible=True`.
   Odpada tekst, nazwy ścieżek i inne metadane, zostają komunikaty MIDI jako linie tekstu.
2. MTF na łatki: `M3Patchilizer.encode` z `code/utils.py` z łatkami BOS i EOS.
3. Model: `CLaMP3Model` z `code/utils.py`, konfiguracja jak w `code/extract_clamp3.py`,
   wagi C2 wczytane przez `load_state_dict` w trybie ścisłym.
4. Cecha globalna jak w `extract_feature` z `--get_global`: segmenty po 512 łatek, ostatni
   segment to ostatnie 512 łatek, średnia cech segmentów ważona ich długością.

Kod nie importuje `extract_clamp3.py`, bo ten plik parsuje argumenty i ładuje model już przy
imporcie. Funkcja `global_feature` w `src/clamp3_tool/embed.py` powtarza jego obliczenie,
a test `tests/test_embed.py` sprawdza ważenie segmentów.

## testy

```sh
uv run --locked pytest -q
CLAMP3_RAW_DIR=$PWD/../../data/raw/clamp3 uv run --locked pytest -q
```

Drugie polecenie dokłada test z prawdziwymi wagami: wymiar 768 i ten sam wynik dla tego samego
pliku. Na CPU trwa kilka sekund.

## problemy

- `w third_party ma być dokładnie jeden katalog clamp3-<commit>`: nie było `setup`.
- `... już istnieje, ale nie pochodzi z ...`: katalog w `third_party` pochodzi z innego archiwum.
  Usuń go ręcznie i uruchom `setup` jeszcze raz.
- Ostrzeżenie `VIRTUAL_ENV ... does not match the project environment` nie wystąpi przy wołaniu
  z partB, bo moduł partB usuwa tę zmienną ze środowiska podprocesu.

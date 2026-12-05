# X5 część B

Część B sprawdza, która metoda atrybucji wskazuje utwory treningowe tak, jak pokazuje to retrening
bez nich. Tu jest kod danych, treningu małego GPT na tokenach REMI, kolejki retreningów i log p.
Wszystkie polecenia uruchamia się z katalogu `partB/`. Lista celów make: `make help`.

## instalacja i testy

Potrzebny jest uv. Środowisko powstaje z `uv.lock`:

```sh
make setup
make test
make lint
make cov
```

`make test` uruchamia testy na CPU bez sieci. Testy CUDA mają marker `gpu` i bez karty są pomijane.
Na serwerze z kartą: `uv run pytest -m gpu`. `make lint` to ruff check, ruff format --check
i `check-config`. `make format` formatuje kod. `make cov` pokazuje pokrycie pakietu `partb`.

## kolejność pracy

```sh
make download ARGS="--only lakh_clean_midi"
make prepare
make check-config
make check-determinism ARGS="--device cuda --real-model"
make train-base
make logp RUN_ID=base PIECES=data/generated/pieces.npy
make queue QUEUE=configs/runs/random.json PIECES=data/generated/pieces.npy
```

1. `download` pobiera Lakh MIDI do `data/raw/`. `prepare` tworzy tokeny w `data/processed/`.
   Szczegóły danych są w `data/README.md`.
2. `check-config` sprawdza `configs/experiment.toml` i wszystkie pliki kolejek w `configs/runs/`.
3. `check-determinism` trenuje ten sam krótki model dwa razy w osobnych procesach. Wynik musi być
   IDENTYCZNE, inaczej retreningi nie mają sensu.
4. `train-base` trenuje model bazowy z `configs/runs/base.json`.
5. `logp` liczy log p utworów pod modelem gotowego przebiegu.
6. `queue` wykonuje listę retreningów. Z `PIECES` każdy przebieg dostaje log p tych utworów.

Pojedynczy przebieg: `make train SPEC=spec.json`. Ścieżki plików utworów w przykładach są umowne.
Utwory to plik .npy z liczbami całkowitymi o kształcie `[N, L]`, bez tokenu BOS.

## konfiguracja

- `configs/experiment.toml`: model, trening, log p i liczby eksperymentu. Kod nie ma wartości
  domyślnych, więc brak klucza zatrzymuje program z nazwą klucza. `train.grad_clip = 0` wyłącza
  przycinanie gradientu.
- `configs/data.toml`: źródło, filtry, tokenizer i podział danych.
- `configs/runs/*.json`: kolejki przebiegów. Każda pozycja ma `run_id`, `seed`, listę `removed`
  z `unit_id` usuniętych utworów i opcjonalne `tags`. `base.json` ma jeden przebieg bazowy.

Inny plik konfiguracji podaje się przez `ARGS="--config inny.toml"`.

## przebiegi

Każdy przebieg ma katalog `runs/<run_id>/`. Zmienna `PARTB_RUNS_DIR` przenosi go w inne miejsce.

| plik | zawartość |
|---|---|
| `spec.json` | specyfikacja przebiegu, powstaje pierwsza |
| `model.pt` | wagi modelu, zapis atomowy |
| `manifest.json` | hashe, wersje, statystyka treningu, powstaje ostatni |
| `logp_<hash>.npy` | log p utworów, nazwa to 12 znaków sha256 pliku utworów |
| `logp_<hash>.json` | z jakich utworów i jakiego modelu pochodzi wynik obok |
| `train.log` | log przebiegu |
| `tb/` | TensorBoard: strata, lr, norma gradientu, strata walidacji |

Podgląd przebiegów: `uv run tensorboard --logdir runs`.

Kolejkę wolno przerwać w dowolnej chwili. Ponowne uruchomienie usuwa przerwane katalogi, pomija
gotowe przebiegi i trenuje resztę. Gotowy przebieg to taki, którego `model.pt` ma sha256
z manifestu. Kolejka pomija go tylko wtedy, gdy manifest zgadza się z bieżącym stanem: hash
konfiguracji, hash danych, hash kodu treningu, wersja torch i CUDA oraz nazwa karty. Inaczej staje
z komunikatem, który pole się różni. Hash kodu obejmuje moduły treningu bez komentarzy
i docstringów, więc poprawka opisu go nie zmienia.

Analiza czyta log p przez `partb.logp_store.load_logp(katalog_przebiegu, plik_utworów)`.
Funkcja sprawdza sha256 utworów, modelu i wyniku, więc nie poda log p innych utworów.

## serwer GPU

Na CUDA trening wymaga `CUBLAS_WORKSPACE_CONFIG=:4096:8`. CLI ustawia tę zmienną, gdy jej brak.
Naraz działa jedna kolejka na katalog przebiegów, pilnuje tego blokada `runs/.queue.lock`.

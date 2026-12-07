# X5 część B

Część B sprawdza, która metoda atrybucji danych treningowych wskazuje te same utwory co retrening.
Uczę mały GPT na tokenach REMI z Lakh MIDI, potem trenuję go od nowa bez wybranych utworów i mierzę,
o ile spada log p utworów wygenerowanych przez model bazowy.

Część B to osobny projekt uv w katalogu `partB/`. Nie korzysta ze środowiska części A z `x5/`.
Każde polecenie z tego pliku uruchamiaj z katalogu `partB/`. Szczegóły danych są w
[data/README.md](data/README.md).

## Wymagania

- uv. Instalacja: `curl -LsSf https://astral.sh/uv/install.sh | sh`. Instalator kładzie uv
  do `~/.local/bin`.
- Python 3.11. Nie instaluj go ręcznie. uv pobierze go sam według `.python-version`.
- Do treningu: Linux z kartą NVIDIA. Pomiary i wszystkie przebiegi robię na RTX 5080 16 GB
  ze sterownikiem 595.99. nvcc nie jest potrzebny.
- Do testów, `download`, `stats` i `prepare` wystarczy Mac albo sam CPU.
- Miejsce na dysku: 1,1 GB na dane części B. Pełny rejestr do `download` bez `--only` to 8,8 GB.
  Na Linuksie `.venv` z torch `2.15.0+cu134` zajmuje ok. 6 GB. Pierwszy `uv sync` na nowej maszynie
  pobiera kilka GB kół CUDA do cache uv, więc licz drugie tyle na `~/.cache/uv`.
- make. Bez make każdy cel da się wpisać ręcznie, polecenia są w `Makefile`.

## Instalacja

```sh
git clone https://github.com/Kaczmarczyk-M/music-ai-attribution.git
cd music-ai-attribution
git switch osoba3/czesc-b
cd partB
uv sync --locked
```

Gałęzi `osoba3/czesc-b` nie ma jeszcze na GitHubie. Do czasu jej wypchnięcia jest tylko w klonie
zespołu na serwerze GPU, w `~/code/siwy/music-ai-attribution`. Na serwerze zrób własny klon z tego
katalogu, a dalej postępuj jak wyżej:

```sh
git clone ~/code/siwy/music-ai-attribution music-ai-attribution
cd music-ai-attribution
git switch osoba3/czesc-b
```

`uv sync --locked` tworzy `.venv` dokładnie z `uv.lock`. Gdy `pyproject.toml` i `uv.lock` się
rozjadą, polecenie kończy się błędem zamiast po cichu zmienić wersje. `make setup` robi to samo.

Na Linuksie torch 2.15.0 przychodzi z indeksu PyTorch `https://download.pytorch.org/whl/cu134`,
czyli jako build `2.15.0+cu134`. Ten build zmierzyłem na RTX 5080: dwa przebiegi w osobnych procesach
dają bitowo te same wagi. Inny build może mieć inne kernele i inne bity, więc lock przypina właśnie ten.
Na macOS torch przychodzi z PyPI i działa na CPU. Reguła jest w `[tool.uv.sources]` w `pyproject.toml`.

Szybki test instalacji:

```sh
uv run python -m partb --help
make test
```

## Kolejność pracy

```sh
make download ARGS="--only lakh_clean_midi"
make stats
make prepare
make check-determinism ARGS="--device cuda --real-model"
make train-base
make generate
make queue QUEUE=configs/runs/random.json PIECES=data/interim/generated.npy
make logp RUN_ID=base PIECES=data/interim/generated.npy
```

Plik `configs/runs/random.json` nie istnieje w repozytorium. Utwórz go przed ostatnim poleceniem,
format jest niżej. Na wspólnym serwerze GPU polecenia z treningiem opakuj we wspólną blokadę,
opis w części Problemy.

1. `download` pobiera archiwum Lakh MIDI `clean_midi` do `data/raw/` i sprawdza sha256.
   Bez `--only` pobiera cały rejestr, razem z plikami dla innych etapów projektu.
   Rejestr wypisuje `uv run python -m partb download --list`.
2. `stats` liczy długości utworów w tokenach i liczbę grup dla kilku wartości E. Nic nie zmienia
   w danych, zapisuje tylko `data/processed/stats.json`. Na serwerze trwa ok. 30 s.
3. `prepare` rozpakowuje archiwum, łączy duplikaty, tokenizuje i dzieli utwory na 1000 train,
   100 val i 400 heldout. Wynik ląduje w `data/processed/`. Drugi `prepare` kończy się błędem,
   bo dane już są. `--force` nadpisuje je i unieważnia stare przebiegi.
4. `check-determinism` trenuje ten sam krótki model dwa razy w osobnych procesach. Wynik musi
   zawierać linię `check-determinism: IDENTYCZNE` i różnicę log p 0. Przy `RÓŻNE` polecenie kończy się
   kodem 1. Wtedy nie trenuj dalej, bo retreningi nie miałyby sensu.
   Bez `--real-model` model jest mały i test trwa sekundy także na CPU.
5. `train-base` uruchamia kolejkę z `configs/runs/base.json`, czyli jeden przebieg bazowy.
   Bez `PIECES` tylko trenuje.
6. `generate` losuje utwory eksperymentu z modelu przebiegu `base`, opis w części Generowanie utworów.
   Wynik trafia do `data/interim/generated.npy`. Dopiero z nim liczy się log p bazy i retreningów.
7. `queue` wykonuje listę retreningów z pliku JSON. Kolejkę wolno przerwać i uruchomić ponownie.
   Gotowe przebiegi są pomijane, przerwane trenują się od nowa.

`PIECES` to plik `.npy` z utworami do log p: liczby całkowite o kształcie `[N, L]`.
`L` musi być równe `experiment.gen_length`, czyli 1024. Utwory nie mogą zawierać tokenów BOS ani PAD,
bo BOS dokleja samo liczenie log p. Kolejka i `train` sprawdzają to przed treningiem.
Z `PIECES` każdy przebieg kolejki zapisuje log p tych utworów. Bez `PIECES` kolejka tylko trenuje.
Utwory eksperymentu robi `make generate`. Do samego testu log p wystarczy początek utworów heldout:

```sh
uv run python -c "import numpy as np; np.save('data/interim/heldout_1024.npy', np.load('data/processed/heldout.npy')[:, :1024])"
```

## Generowanie utworów

`make generate` robi 100 utworów po 1024 tokeny od BOS z temperaturą 1. Liczby biorę z `[experiment]`
w `configs/experiment.toml`: `n_generated`, `gen_length` i `temperature`. Model to `runs/<RUN_ID>/model.pt`
ukończonego przebiegu, domyślnie `RUN_ID=base`. Przebieg bez `manifest.json` albo z modelem o innym
sha256 niż w manifeście kończy komendę błędem.

```sh
make generate RUN_ID=base OUT=data/interim/generated.npy ARGS="--seed 7"
```

- Wynik to `.npy` typu `uint16` o kształcie `[100, 1024]`, bez BOS. Ten format przyjmują `logp --pieces`
  i `queue --pieces`.
- Obok `.npy` leży `.json` z polami: `run_id`, `model_sha256`, `seed`, `temperature`, `count`, `length`,
  `batch_size`, `pieces_sha256`, `torch_version`, `device`.
- Logity PAD, BOS i EOS są ustawione na minus nieskończoność. EOS maskuję, żeby każdy utwór miał dokładnie
  1024 tokeny, bo log p liczy się na stałych oknach.
- Model nie ma pamięci podręcznej kluczy i wartości. Każdy krok liczy cały prefiks od BOS. Ostatni token
  powstaje z okna 1024 tokenów, czyli równego `block_size`.
- Losowanie idzie przez własny `torch.Generator` z ziarnem `--seed`, domyślnie 20261207. Generowanie jest
  w fp32 bez autocast. Wynik zależy też od `--batch-size`, domyślnie 25, i od urządzenia. Obie wartości
  są w `.json`. Te same trzy ustawienia dają ten sam plik.
- Istniejący plik wyniku chroni `--force`. Bez niego komenda się zatrzymuje.

Plik kolejki to lista specyfikacji. `run_id` jest nazwą katalogu przebiegu, `seed` ziarnem,
`removed` posortowaną listą `unit_id` usuniętych utworów z `units.csv`, `tags` tylko opisem:

```json
[
  {"run_id": "rand-00", "seed": 0, "removed": [17, 342, 1088], "tags": ["random"]}
]
```

Przed długą kolejką sprawdź plik: `uv run python -m partb check-config configs/runs/random.json`.
Bez argumentów `check-config` sprawdza `configs/experiment.toml` i wszystkie `configs/runs/*.json`.

Log p jednego gotowego przebiegu liczy `make logp RUN_ID=base PIECES=data/interim/generated.npy`.
Wynik trafia do `runs/base/logp_<hash>.npy`, tego samego pliku, który czyta kolejka. Dlatego inny
`--batch-size` albo inne urządzenie niż w przebiegu wymaga własnej ścieżki w `--out`.
Jeden przebieg bez kolejki: `make train SPEC=spec.json`, gdzie `spec.json` to jeden obiekt
w formacie jak wyżej. Gotowego przebiegu `train` nie trenuje drugi raz. Z `PIECES` dolicza tylko
brakujący log p.

## Gdzie są wyniki

Dane leżą w `data/`, przebiegi w `runs/`. Oba katalogi są w `.gitignore`. Zmienne `PARTB_DATA_DIR`
i `PARTB_RUNS_DIR` przenoszą je gdzie indziej, na przykład na większy dysk.

- `data/raw/`: pobrane pliki w oryginale, po sprawdzeniu sha256 tylko do odczytu. Nie usuwaj ich.
- `data/interim/`: rozpakowane archiwum i cache wyników na plik MIDI, ok. 830 MB. Wolno go usunąć,
  `prepare` odtworzy go z `raw/`.
- `data/processed/`: gotowe dane, ok. 15 MB. Po `prepare` pliki mają prawa 0444.

Pliki w `data/processed/`:

- `train.npy`, `val.npy`, `heldout.npy`: `uint16` o kształcie `[N, 4096]`. Wiersz to pierwsze 4096
  tokenów REMI jednego utworu, bez BOS i EOS.
- `units.csv`: jeden wiersz na utwór. `unit_id` jest unikalne w całym zbiorze, `row` to numer
  wiersza w `<split>.npy`. Są też artysta, tytuł i sha256 pliku źródłowego.
- `vocab.json`: rozmiar słownika i id tokenów PAD, BOS i EOS.
- `tokenizer.json`: zapis tokenizera MidiTok REMI.
- `sources.csv`: status każdego pliku z archiwum, także odrzuconych.
- `near_duplicates.csv`: pominięte bliskie duplikaty i utwory, które zostały zamiast nich.
- `manifest.json`: sha256 każdego pliku powyżej, konfiguracja danych, liczności, wersje bibliotek,
  commit gita.
- `stats.json`: wynik `stats`. Nie wchodzi do manifestu.

Każdy przebieg ma katalog `runs/<run_id>/`:

- `spec.json`: specyfikacja przebiegu, powstaje pierwsza.
- `model.pt`: same wagi modelu, ok. 20 MB, zapis atomowy.
- `manifest.json`: hashe konfiguracji, danych i kodu, wersje torch i CUDA, nazwa karty, straty
  z każdej epoki, czas. Powstaje ostatni. Katalog bez niego to przebieg przerwany.
- `logp_<hash>.npy` i `logp_<hash>.json`: log p utworów i opis, z jakich utworów i jakiego modelu
  pochodzi. `<hash>` to 12 pierwszych znaków sha256 pliku utworów.
- `train.log`: log przebiegu.
- `tb/`: TensorBoard. Skalary `train/loss`, `train/lr`, `train/grad_norm`, `train/epoch_loss`,
  `train/clipped_steps` i `val/loss`.

W `runs/` są jeszcze `.queue/` z kopiami specyfikacji dla procesów treningu i `.queue.lock`.

Log p w analizie czytaj przez `partb.logp_store.load_logp(katalog_przebiegu, plik_utworów)`.
Funkcja sprawdza sha256 utworów, modelu i wyniku, więc nie poda log p innych utworów.
Sprawdza też, że wynik policzono z `eval.logp_batch_size` na urządzeniu, na którym przebieg trenował.

TensorBoard lokalnie:

```sh
uv run tensorboard --logdir runs
```

Z serwera przez tunel ssh. `serwer-gpu` to host z Twojego `~/.ssh/config`:

```sh
ssh -L 6006:localhost:6006 serwer-gpu
export PATH=$HOME/.local/bin:$PATH
cd ~/code/siwy/music-ai-attribution/partB
uv run tensorboard --logdir runs --port 6006
```

`~/code/siwy/music-ai-attribution` to klon zespołu na serwerze. Przy własnym klonie wpisz jego ścieżkę.

Potem otwórz http://localhost:6006 na swoim komputerze.

## Cele make

Pełna lista z opisami: `make help`. Dodatkowe argumenty CLI podaje się przez `ARGS="..."`.

- `make help`: lista celów.
- `make setup`: `uv sync --locked`, venv zgodny z `uv.lock`.
- `make test`: testy na CPU bez sieci, bez testów z markerem `gpu`.
- `make test-gpu`: testy CUDA, tylko na maszynie z kartą NVIDIA.
- `make cov`: testy z pokryciem pakietu `partb`, też bez testów `gpu`.
- `make lint`: ruff check, ruff format --check i `check-config`.
- `make format`: formatuje kod i sortuje importy.
- `make check-config`: sprawdza `experiment.toml` i wszystkie `configs/runs/*.json`.
- `make download`: pobiera dane, część B potrzebuje tylko `ARGS="--only lakh_clean_midi"`.
- `make stats`: długości utworów w tokenach, zapis do `data/processed/stats.json`.
- `make prepare`: tworzy `data/processed/`.
- `make check-determinism`: dwa krótkie treningi w osobnych procesach i porównanie bitów.
- `make train-base`: kolejka z `configs/runs/base.json`, opcjonalnie `PIECES=...`.
- `make queue`: kolejka z `QUEUE=plik.json`, opcjonalnie `PIECES=...`.
- `make train`: jeden przebieg z `SPEC=plik.json`, opcjonalnie `PIECES=...`.
- `make logp`: log p utworów pod gotowym przebiegiem, `RUN_ID=... PIECES=...`.
- `make generate`: utwory eksperymentu, `RUN_ID=base OUT=data/interim/generated.npy`.

Przykłady z `ARGS`:

```sh
make prepare ARGS="--workers 4"
make test ARGS="-k harness"
make queue QUEUE=configs/runs/random.json ARGS="--device cuda"
```

## Testy i lint

```sh
make test
make cov
make lint
make format
```

`make test` działa na CPU i bez internetu, także na maszynie z kartą. Pomija testy z markerem `gpu`.
Na Macu 547 testów trwa ok. 30 s. Testy CUDA zajmują kartę, więc na wspólnym serwerze uruchom je
pod wspólną blokadą:

```sh
flock ~/code/siwy/scratch/gpu.lock make test-gpu
```

Samo `uv run pytest` bez `-m` uruchamia wszystkie testy, na maszynie z CUDA także testy `gpu`.

`make lint` musi przejść przed każdym commitem.

## Powtarzalność

Retrening ma powtórzyć przebieg bazowy co do bitu, poza usuniętymi utworami. Dlatego:

- `uv.lock` przypina wersje wszystkich bibliotek. Instaluj tylko przez `uv sync --locked`.
  Nie aktualizuj locka bez zgody zespołu, bo zmiana torch zmienia wyniki.
- Ziarna są w konfiguracji: `train.seed` w `configs/experiment.toml`, `seed` każdego przebiegu
  w pliku kolejki, `split.seed` w `configs/data.toml`. Kolejność batchy zależy tylko od ziarna
  i numeru epoki, nie od listy usuniętych utworów. Usunięte utwory zostają w batchu z wagą straty 0.
- `CUBLAS_WORKSPACE_CONFIG=:4096:8` jest potrzebne do deterministycznego cuBLAS. `python -m partb`
  ustawia tę zmienną sam, gdy jej brak. Nie musisz jej eksportować. Trening na CUDA przyjmuje tylko
  tę wartość, bo inny rozmiar przestrzeni roboczej może zmienić algorytmy cuBLAS.
- `TRITON_DEFAULT_FP_FUSION=1` utrwala zachowanie Tritona 3.9, z którym zmierzyłem determinizm.
  `python -m partb` i sam trening ustawiają tę zmienną, gdy jej brak. Wartość 0 zmienia kernele,
  więc trening na CUDA jej nie przyjmuje.
- `train.deterministic = true` włącza `torch.use_deterministic_algorithms`, wyłącza TF32
  i cudnn.benchmark. Przy `compile = true` Inductor dostaje flagi `deterministic`
  i `fallback_random`. Z nimi torch.compile z flash SDPA daje te same bity w osobnych procesach.
- `train.grad_clip = 0` wyłącza przycinanie gradientu. Z progiem 1,0 przycinany był co dwudziesty krok,
  prawie tylko w pierwszej epoce, a próg sprawiał, że usunięte utwory zmieniały skalę kroku. Bez progu
  trening jest stabilny i ma niższy val loss. AdamW nadal dzieli każdy krok przez średnią kwadratów
  całego gradientu, więc wkład pozostałych utworów nie jest dokładnie taki jak w bazie. Tak samo
  działa każdy retrening bez części danych.
- `train.epochs = 20` wynika z próby na prawdziwych danych. Przy 10 epokach val loss jeszcze spadał,
  przy 30 i 40 model się przeucza. Jeden trening trwa około minuty na RTX 5080.
- Manifest przebiegu zapisuje hash konfiguracji, danych i kodu treningu, wersję torch i CUDA
  oraz nazwę karty. Kolejka nie pominie gotowego przebiegu z innym stanem. Staje z komunikatem,
  które pole się różni. Przebiegi z Maca i z serwera nie mieszają się.
- Konfiguracja i dane są zamrożone po commicie. Nowy zbiór danych rób w osobnym katalogu przez
  `PARTB_DATA_DIR`, nie przez `prepare --force`.

Bramka przed eksperymentem: dokładne powtórzenie przebiegu bazowego ma odtworzyć log p każdego utworu
z dokładnością do 1e-4 nata. `check-determinism` sprawdza to na danych syntetycznych. Na prawdziwych
danych zrób kolejkę z kopią bazy pod inną nazwą, na przykład `configs/runs/gate.json`:

```json
[
  {"run_id": "base-repeat", "seed": 0, "removed": [], "tags": ["gate"]}
]
```

```sh
flock ~/code/siwy/scratch/gpu.lock make train-base PIECES=data/interim/generated.npy
flock ~/code/siwy/scratch/gpu.lock make queue QUEUE=configs/runs/gate.json PIECES=data/interim/generated.npy
uv run python -c "import numpy as np; from pathlib import Path; from partb.logp_store import load_logp; p = Path('data/interim/generated.npy'); print(np.abs(load_logp(Path('runs/base'), p) - load_logp(Path('runs/base-repeat'), p)).max())"
```

Wypisana liczba musi być najwyżej 1e-4. Przy deterministycznym treningu wychodzi 0.

## Licencje danych

Dane nie są w repozytorium. `download` pobiera je ze stron autorów.

- Lakh MIDI `clean_midi`, autor Colin Raffel, licencja CC BY 4.0. Tylko ten zbiór trafia do treningu
  części B. Publikacja wyników wymaga cytowania pracy doktorskiej Raffela, pełny opis jest
  w [data/README.md](data/README.md).
- Kod i wagi CLaMP 3 oraz XLM-RoBERTa: MIT.
- MAESTRO v2 i pliki benchmarku dattri: CC BY-NC-SA 4.0, tylko do celów niekomercyjnych.
  Pobiera je tylko pełny `download` bez `--only`.

Tabela z adresami, rozmiarami i sha256 każdego pliku jest w [data/README.md](data/README.md).

## Problemy

- `uv: command not found` po ssh. Nieinteraktywna sesja ssh nie czyta pliku, który dopisuje
  `~/.local/bin` do PATH. Na początku każdej sesji albo skryptu wpisz
  `export PATH=$HOME/.local/bin:$PATH`.
- Błąd `Deterministyczny trening na CUDA wymaga CUBLAS_WORKSPACE_CONFIG=:4096:8`.
  W środowisku jest inna wartość tej zmiennej, a CLI nie nadpisuje istniejącej. Wpisz
  `unset CUBLAS_WORKSPACE_CONFIG` albo `export CUBLAS_WORKSPACE_CONFIG=:4096:8`. Ten sam błąd
  pojawi się we własnym skrypcie, który woła trening z `partb.train` bez `python -m partb`.
  Błąd o `TRITON_DEFAULT_FP_FUSION` rozwiązuje `unset TRITON_DEFAULT_FP_FUSION`.
- `UserWarning: TRITON_DEFAULT_FP_FUSION is unset` z pakietu triton. Proces nie ustawił tej zmiennej
  przed kompilacją, na przykład własny skrypt z `torch.compile`. Ostrzeżenie nie zmienia wyniku,
  bo brak zmiennej w Tritonie 3.9 znaczy to samo co 1. Ucisza je `export TRITON_DEFAULT_FP_FUSION=1`.
- `Błąd: brak .../data/processed/manifest.json`. Dane nie są przygotowane. Uruchom
  `make download ARGS="--only lakh_clean_midi"` i `make prepare`. Kolejka sprawdza to przed
  utworzeniem katalogu przebiegu, więc w `runs/` nic nie zostaje.
- Brak miejsca na dysku. Pełny `download` to 8 835 387 304 bajty, `du -sh data/raw` pokazuje 8,3G.
  Część B potrzebuje tylko `--only lakh_clean_midi`, 234 MB, w `download --list` 223,4 MiB.
  Sprawdź wolne miejsce przez `df -h .`.
  Dane przenieś na inny dysk przez `export PARTB_DATA_DIR=/inny/dysk/partb-data`.
- Długie zadania przez ssh uruchamiaj w screen, tmux na serwerze nie ma. Zerwane połączenie
  nie przerwie wtedy treningu:

  ```sh
  screen -S partb
  export PATH=$HOME/.local/bin:$PATH
  cd ~/code/siwy/music-ai-attribution/partB
  flock ~/code/siwy/scratch/gpu.lock make queue QUEUE=configs/runs/random.json PIECES=data/interim/generated.npy
  ```

  Odłącz się przez Ctrl-a, potem d. Wróć przez `screen -r partb`, listę sesji pokazuje `screen -ls`.
  Gdy kolejka jednak padnie, uruchom ją ponownie tym samym poleceniem.
- `Inna kolejka już działa na ...`. Na jednym katalogu `runs/` naraz działa jedna kolejka.
  Blokada `runs/.queue.lock` zwalnia się sama, gdy proces zginie. Ta blokada nie chroni karty przed
  innymi klonami. Na serwerze zespołu każdy proces na GPU opakuj we wspólną blokadę
  `~/code/siwy/scratch/gpu.lock`, na przykład `flock ~/code/siwy/scratch/gpu.lock make train-base`.
  Tak samo `queue`, `train`, `check-determinism --device cuda` i `make test-gpu`. Blokada działa
  tylko wtedy, gdy wszyscy podają tę samą ścieżkę.
- Pełny ślad błędu daje `-v` przed komendą albo po niej, na przykład
  `uv run python -m partb queue -v configs/runs/base.json`. Bez `-v` pełny ślad błędu przebiegu
  jest w `runs/<run_id>/train.log`.

# X5 część B

Część B sprawdza, która metoda atrybucji danych treningowych wskazuje te same utwory co retraining.
Uczę mały GPT na tokenach REMI z Lakh MIDI, potem trenuję go od nowa bez wybranych utworów i mierzę,
o ile spada log p utworów wygenerowanych przez model z base run.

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
make logp RUN_ID=base PIECES=data/interim/generated.npy
```

Dalsze kroki, czyli B3, gate, B1, B0 i retrainingi, są w części Eksperyment. Na wspólnym serwerze
GPU polecenia z treningiem opakuj we wspólną blokadę, opis w części Problemy.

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
   kodem 1. Wtedy nie trenuj dalej, bo retrainingi nie miałyby sensu.
   Bez `--real-model` model jest mały i test trwa sekundy także na CPU.
5. `train-base` uruchamia kolejkę z `configs/runs/base.json`, czyli jeden base run.
   Bez `PIECES` tylko trenuje.
6. `generate` losuje utwory eksperymentu z modelu przebiegu `base`, opis w części Generowanie utworów.
   Wynik trafia do `data/interim/generated.npy`. Dopiero z nim liczy się log p base run i retrainingów.
7. `logp` liczy log p utworów pod gotowym przebiegiem. Retrainingi idą przez `queue`, która wykonuje
   listę przebiegów z pliku JSON. Kolejkę wolno przerwać i uruchomić ponownie. Gotowe przebiegi
   są pomijane, przerwane trenują się od nowa.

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
- Model nie ma KV cache. Każdy krok liczy cały prefiks od BOS. Ostatni token
  powstaje z okna 1024 tokenów, czyli równego `block_size`.
- Losowanie idzie przez własny `torch.Generator` z seedem `--seed`, domyślnie 20261207. Generowanie jest
  w fp32 bez autocast. Wynik zależy też od `--batch-size`, domyślnie 25, i od urządzenia. Obie wartości
  są w `.json`. Te same trzy ustawienia dają ten sam plik.
- Istniejący plik wyniku chroni `--force`. Bez niego komenda się zatrzymuje.

Plik kolejki to lista specyfikacji. `run_id` jest nazwą katalogu przebiegu, `seed` seedem treningu,
`removed` posortowaną listą `unit_id` usuniętych utworów z `units.csv`, `tags` tylko opisem:

```json
[
  {"run_id": "rand-00", "seed": 0, "removed": [17, 342, 1088], "tags": ["random"]}
]
```

Kolejki eksperymentu nie pisze się ręcznie. Robią je `make queues-baseline` i `make queues-top20`,
opis w części Eksperyment.

Przed długą kolejką sprawdź plik: `uv run python -m partb check-config configs/runs/random.json`.
Bez argumentów `check-config` sprawdza `configs/experiment.toml` i wszystkie `configs/runs/*.json`.

Log p jednego gotowego przebiegu liczy `make logp RUN_ID=base PIECES=data/interim/generated.npy`.
Wynik trafia do `runs/base/logp_<hash>.npy`, tego samego pliku, który czyta kolejka. Dlatego inny
`--batch-size` albo inne urządzenie niż w przebiegu wymaga własnej ścieżki w `--out`.
Jeden przebieg bez kolejki: `make train SPEC=spec.json`, gdzie `spec.json` to jeden obiekt
w formacie jak wyżej. Gotowego przebiegu `train` nie trenuje drugi raz. Z `PIECES` dolicza tylko
brakujący log p.

## Eksperyment

Po `make generate` eksperyment idzie w kolejności z kroków 14-19 planu. Każdy cel make woła
`uv run python -m partb <komenda>`. Opcje modułu przechodzą bez zmian przez `ARGS="..."`,
a `uv run python -m partb <komenda> --help` je wypisuje. Polecenia z GPU opakuj w blokadę
`flock ~/code/siwy/scratch/gpu.lock`. Na serwerze najpierw `export PATH=$HOME/.local/bin:$PATH`.

```sh
make pieces
make b3
make queues-baseline
flock ~/code/siwy/scratch/gpu.lock make queue QUEUE=configs/runs/gate.json PIECES=data/interim/generated.npy
flock ~/code/siwy/scratch/gpu.lock make gate ARGS="--device cuda"
make ngram
flock ~/code/siwy/scratch/gpu.lock make gradcos ARGS="--device cuda"
flock ~/code/siwy/scratch/gpu.lock make clamp3 ARGS="--device cuda"
make audit
make collapse
make queues-top20
flock ~/code/siwy/scratch/gpu.lock make queue QUEUE=configs/runs/random.json PIECES=data/interim/generated.npy
flock ~/code/siwy/scratch/gpu.lock make queue QUEUE=configs/runs/top20.json PIECES=data/interim/generated.npy
make verdict
make verdict-all
```

Czasy z RTX 5080 dla pełnych danych: `pieces`, `b3` z `ARGS="--workers 16"`, `ngram` i `audit` po kilka
sekund na CPU, `gradcos` 30 s, `clamp3` 146 s z diagnostyką okien, 65 s z `--no-windows`, jeden
retraining 62-66 s. Kolejka `random.json` pomija R1..R6
wytrenowane w gate, bo specyfikacje są identyczne.

### wybrane utwory

`make pieces` losuje 30 ze 100 wygenerowanych utworów: `default_rng(20261204).permutation(100)[:30]`.
Seed to `experiment.bootstrap_seed` z `configs/experiment.toml`. Wynik to `results/b1/pieces.json`:

```json
{"seed": 20261204, "source": "data/interim/generated.npy", "source_sha256": "8042d1d5...", "indices": [43, 63, 12]}
```

`indices` ma 30 pozycji i jest kolejnością oceny. Ten plik commituję przed B1. Drugie `make pieces`
z tymi samymi utworami nic nie zmienia. Inne `generated.npy` daje błąd zamiast nadpisania.

Metody B1, `queues top20`, `audit` i `verdict` czytają ten plik przez `load_verified_selection`.
Brak pliku kończy je błędem. `source_sha256` musi być sha256 `generated.npy`, a `indices` muszą być
pierwszymi pozycjami permutacji z zapisanym seedem. Seed wyboru to ten sam
`experiment.bootstrap_seed`, którego używa bootstrap w `verdict`. Osobnego pola w konfiguracji nie
dodaję, bo zmiana `experiment.toml` unieważnia gotowe przebiegi. Bootstrap bierze więc osobny strumień:
pierwsze dziecko `SeedSequence(20261204)`, niezależne od strumienia `default_rng(20261204)` z wyboru.

### B3: flaga kopii

`make b3` sprawdza, czy model kopiuje fragmenty utworów treningowych. Melodia utworu to najwyższa
nuta w każdym momencie startu nut, ze wszystkich ścieżek. Z melodii biorę ciąg interwałów.
Dla każdego ze 100 utworów liczę najdłuższy wspólny spójny ciąg interwałów z dowolnym utworem train.
Próg to 95. percentyl tej samej liczby dla 400 utworów heldout, uciętych do 1024 tokenów jak utwory
wygenerowane. Utwór dostaje flagę, gdy jego wynik przekracza próg.

Wyniki w `results/b3/`:

- `copies.csv`: `piece,max_len,unit_id,flagged`. `max_len` liczę w interwałach, czyli L interwałów
  to L+1 kolejnych nut. `unit_id` to utwór train z tym fragmentem, przy remisie niższy wiersz.
- `heldout.csv`: `unit_id,max_len,train_unit_id` dla 400 utworów heldout, z nich jest próg.
- `pair_max_len.npy`: `int16` o kształcie `[100, 1000]`, ta sama statystyka dla każdej pary utwór
  i utwór train. Wiersz to utwór z `generated.npy`, kolumna to wiersz `train.npy`. Maksimum wiersza
  równa się `max_len` z `copies.csv`, polecenie to sprawdza.
- `summary.json`: próg, liczby utworów z flagą, opis macierzy par, sha256 plików danych i ustawienia.

`b3` porównuje sha256 `train.npy`, `heldout.npy`, `units.csv` i `tokenizer.json` z manifestem danych.
`ARGS="--workers 16"` liczy macierz par w 16 procesach.

Stan z 7.12.2026: próg 21 interwałów, flagę mają 2 ze 100 utworów, 96 i 64. Żaden z nich nie jest
wśród 30 ocenianych. Macierz par ma 116 par powyżej progu i oba utwory z flagą mają po kilka źródeł,
więc jedno `unit_id` z `copies.csv` nie wystarcza do audytu. Wyniki retrainingów podaję osobno
dla utworów z flagą.

### kolejki

`make queues-baseline` pisze trzy pliki do `configs/runs/`:

- `random.json`: R1..R20. Każdy usuwa 20 utworów losowanych bez zwracania z 1000 utworów train.
  Losowanie idzie z jednego `default_rng(20261205)` po kolei, więc R1..R6 nie zależą od liczby przebiegów.
- `seed1.json`: s1, model z seedem `experiment.seed_alt` bez usuniętych utworów.
- `gate.json`: osiem treningów gate, czyli base-repeat, s1 i R1..R6.

`make queues-top20` zamienia `results/b1/<metoda>/top20.json` trzech metod na jedną kolejkę
`configs/runs/top20.json` z 90 przebiegami. Przebieg `top20-gradcos-p43` usuwa 20 utworów, które metoda
wskazała dla utworu 43. Przebiegi idą utwór po utworze w kolejności z `pieces.json`, w każdej trójce
gradcos, clamp3 i ngram, jak w kroku 18 planu. Każde trzy przebiegi kończą jeden utwór. Przerwana
kolejka zostawia więc pierwsze utwory ze wszystkimi metodami, a `verdict` może iść na pierwszych
ukończonych utworach. Polecenie sprawdza `pieces.json` wobec `generated.npy`, nazwę metody, kolejność
utworów, 20 różnych `unit_id` z train i `pieces_sha256`, który musi być sha256 `pieces.json`.
`ARGS="--methods gradcos ngram"` wybiera metody, dozwolone są tylko te trzy. Każdy retraining ma seed
base run i tę samą kolejność batchy. Usunięte utwory zostają w batchu z wagą 0 w loss.

GradDot to tylko diagnostyka i nie dostaje retrainingów.

### gate efektu

Gate sprawdza przed B1, czy usunięcie 20 utworów widać ponad szumem treningu. Po kolejce `gate.json`
`make gate` liczy średni log p tokenu każdego z 1000 utworów train pod base, s1 i R1..R6. Szum to s1
minus base. Spadek utworu to base minus R. Gate przechodzi, gdy mediana spadku usuniętych utworów
przekracza medianę spadku zostawionych o co najmniej 2 odchylenia szumu, licząc razem wszystkie
przebiegi R. Druga część to dokładne powtórzenie: log p 100 utworów pod base i base-repeat różni się
najwyżej o 1e-4 nata. Kod wyjścia 1 znaczy, że gate nie przeszedł.

Przed liczeniem `gate` sprawdza specyfikację z manifestu każdego przebiegu. base i base-repeat mają
seed `train.seed` i nic nie usuwają, s1 ma seed `experiment.seed_alt` i nic nie usuwa, każdy R ma
seed `train.seed` i `experiment.units_removed` usuniętych. Wszystkie, razem z base-repeat, muszą mieć
tę samą konfigurację, dane, kod treningu i urządzenie. Inny rodzaj przebiegu kończy polecenie błędem.

Wynik w `results/gate/effect.json`: `passed` dla całego gate, `repeat.max_abs_diff`, `effect.pooled`
dla wszystkich R razem, `effect.random_runs` dla każdego R i `effect.all_runs_passed`. Log p utworów
train zapisuje się w `data/interim/unit_logp/<run_id>.npy` z opisem `.json`, drugi przebieg go czyta.

Stan z 7.12.2026: gate przeszedł. Powtórzenie daje różnicę 0. Odchylenie szumu to 0,0209 nata
na token. Usunięte tracą w medianie 0,3464 nata na token, zostawione 0,0096, czyli 16,09 odchylenia
przy progu 2. Każdy z sześciu R przechodzi osobno, od 13,94 do 18,53 odchylenia.

### B1: trzy metody

Każda metoda liczy dla 30 utworów z `pieces.json` wynik względem 1000 utworów train i zapisuje
`results/b1/<metoda>/`:

- `scores.npy`: `float32` o kształcie `[30, 1000]`. Wiersz i to utwór `indices[i]`, kolumna j to
  wiersz j w `train.npy`. Wyższy wynik znaczy większy wpływ albo podobieństwo.
- `top20.json`: `{"method", "pieces_sha256", "pieces": [{"piece", "unit_ids", "scores"}]}`. `unit_ids`
  to 20 `unit_id` z `units.csv` od najlepszego. Remis wygrywa niższy wiersz train. `pieces_sha256`
  to sha256 pliku `results/b1/pieces.json`, więc każda zmiana tego pliku unieważnia top-20.
- `meta.json` albo `run.json`: ustawienia, hashe wejść, czasy, podsumowanie i huby, czyli ile różnych
  utworów train zajmuje 600 miejsc list top-20.

Każda metoda wymaga `results/b1/pieces.json` i porównuje sha256 plików danych z manifestem.
`meta.json` ngram i `run.json` clamp3 zapisują sha256 `train.npy`, `units.csv` i `tokenizer.json`.

Metody:

- `make ngram`, metoda ngram, CPU. Cechy to n-gramy interwałów melodii dla n od 3 do 6 w jednym
  worku, waga to liczba wystąpień razy wygładzone IDF z 1000 utworów train, wynik to cosinus.
  Interwały nie zależą od transpozycji.
- `make gradcos`, metody gradcos i graddot, GPU. Gradient utworu to gradient -log p jego 1024
  tokenów od BOS pod modelem base. Gradient utworu train to gradient sumy CE po jego 4 oknach
  treningowych. Gradienty są pełne, 5 073 664 wymiarów, bez projekcji, w fp32 z deterministycznymi
  kernelami. GradCos to cosinus, GradDot to iloczyn skalarny. Wynik ląduje w `results/b1/gradcos/`
  i `results/b1/graddot/`. Opcja `--run` wybiera inny przebieg niż base. `meta.json` ma sanity check
  w polu `sanity`: początki 30 utworów train po 1024 tokeny idą jako zapytania tą samą drogą co utwory
  wygenerowane, zapisane jest miejsce własnego utworu w rankingu.
- `make clamp3`, metoda clamp3, GPU. Tokeny idą do MIDI ze 480 tickami na ćwierćnutę i tempem 120,
  potem do globalnego embeddingu CLaMP 3 C2 o wymiarze 768. Wynik to cosinus. Embeddingi liczy osobny
  projekt uv w `tools/clamp3`, wołany jako podproces przez `uv run --project tools/clamp3 --locked`.
  Pierwsze uruchomienie tworzy `tools/clamp3/.venv` i potrzebuje sieci. Kod i wagi CLaMP 3 bierze
  z `data/raw/clamp3/`, czyli z pełnego `download`. MIDI i embeddingi zostają w `data/interim/clamp3/`.
  `run.json` ma sanity check: początki 30 utworów train po 1024 tokeny i ranga ich własnego utworu.
  Pole `windows` to diagnostyka hubów: każdy utwór train dzielę na 4 okna po 1024 tokeny i biorę
  największy cosinus po oknach. Ten wariant nie zmienia `scores.npy` ani `top20.json`, jego macierz
  leży w `data/interim/clamp3/scores_windows.npy`. `--no-windows` go pomija. Każde wywołanie narzędzia
  ma limit czasu `--timeout`, domyślnie 3600 s. Opis narzędzia jest w [tools/clamp3/README.md](tools/clamp3/README.md).
- `make audit`, CPU, po trzech metodach. Zapisuje `results/b1/audit.json`: udział skopiowanych źródeł
  z B3 w top-20 każdej metody i w zbiorach R1..R20 na tych samych utworach, huby każdej metody
  i średnią część wspólną list dwóch metod.
- `make collapse`, CPU, po czterech macierzach. Zapisuje `results/b1/collapse.json`: diagnostykę
  collapse z [ARIA26, arXiv 2605.16181] dla gradcos, graddot, clamp3 i ngram, sha256 każdego
  `scores.npy` i jego kształt. Macierz S^seg to `scores.npy` po transpozycji: wiersze to 1000 utworów
  train, kolumny to 30 zapytań. Przed liczeniem moduł sprawdza kształt i to, czy wyniki z `top20.json`
  leżą w tych samych komórkach `scores.npy`.

Stan z 7.12.2026 dla 30 utworów: średni cosinus top-1 wynosi 0,088 dla gradcos, 0,664 dla clamp3,
a mediana top-1 dla ngram to 0,027. W sanity checku gradcos i graddot własny utwór jest pierwszy w 30 z 30
początków, w sanity checku clamp3 w 26 z 30. 600 miejsc list top-20 zajmuje 430 różnych utworów w gradcos,
326 w ngram i tylko 243 w clamp3. W clamp3 utwór 2513 jest w 21 z 30 list, 8429 w 20. W ngram
najczęstszy utwór 7221 jest w 10 listach, w gradcos utwór 1559 w 6. Listy dwóch metod mają średnio
od 0,33 do 0,7 wspólnych utworów na 20. Wariant clamp3 z oknami train po 1024 tokeny ma 305 różnych
utworów, najczęstszy jest w 12 listach, a z wynikiem głównym dzieli średnio 7,7 utworu na 20. Huby
clamp3 biorą się więc po części z różnicy długości: embedding train to średnia z 4096 tokenów.
Retrainingi clamp3 usuwają w dużej części ten sam zbiór, więc jego 30 wyników nie jest niezależnych.
Audyt: żaden z 30 ocenianych utworów nie ma skopiowanego źródła, więc udział skopiowanych w top-20
każdej metody i w R1..R20 wynosi 0.

Definicje w `collapse.json` idą za rozdziałem 3.2 ARIA i kodem autorów. kappa to średnia wartość
bezwzględna korelacji Pearsona między kolumnami S^seg, bez przekątnej. r_i to sigma_i^2 podzielone
przez sumę kwadratów wartości osobliwych. SVD liczę na surowej macierzy, bez centrowania. ARIA nie pisze
tego wprost, ale tak liczy kod autorów. r2:5 to suma r2..r5 bez r1, bo tylko ta wersja zgadza się
z tabelą 1 ARIA. p to średni udział energii kolumny niesiony przez jej średnią. To nie jest p-wartość.
ARIA nie ma progu collapse. Jedyna liczba to r1 >= 0,5 z legendy rysunku 1, opisana jako dominacja jednej
składowej. Pole `collapsed` to dokładnie ten próg. Obok jest `r1_centered`, czyli r1 po odjęciu średniej
każdej kolumny. Tego pola nie ma w ARIA. Top-20 nie zależy od przesunięcia kolumny, więc to pole
pokazuje, ile z r1 zostaje bez samego przesunięcia. r_i zależy też od skali kolumn, więc jest jeszcze
`r1_standardized`, r1 po sprowadzeniu każdej kolumny do średniej 0 i odchylenia 1. `v1_sign_share` to
udział zapytań, w których pierwsza oś macierzy wycentrowanej ma znak większości. kappa bierze wartość
bezwzględną korelacji, więc sama nie mówi, czy zapytania przesuwa ta sama oś. Mówi to dopiero znak.

Stan z 7.12.2026: gradcos ma kappa 0,118, r1 0,140, r2:5 0,311 i p 0,071. graddot ma 0,119, 0,151,
0,324 i 0,071. Liczbowo to prawie kappa i r1 GradCos i GradDot z tabeli 1 ARIA dla MusicTransformer
na MAESTRO: kappa 0,123 i 0,129, r1 0,137 i 0,147. Dno szumu zależy jednak od kształtu macierzy.
Dla macierzy iid 1000 x 30 r1 wynosi ok. 0,045 i kappa 0,026, dla 5000 x 178 z ARIA 0,008 i 0,011.
Zgodność liczb nie znaczy więc tej samej odległości od szumu. Pierwsza oś gradcos i graddot ma znak
większości tylko w 16 z 30 zapytań.

clamp3 ma r1 0,985, p 0,966 i kappa 0,527. Prawie cała energia to stały cosinus w kolumnie. Po centrowaniu
r1 wynosi 0,592, po standaryzacji 0,572, a pierwsza oś ma ten sam znak w 29 z 30 zapytań. To jedna oś
po stronie train, wspólna dla zapytań, zgodna z hubami clamp3. ngram ma r1 0,938, p 0,433 i kappa 0,279,
po centrowaniu r1 0,931. Tu r1 bierze się ze skali: kolumna utworu 73 niesie 67% energii po centrowaniu.
Po standaryzacji r1 ngram spada do 0,382, a znak pierwszej osi zgadza się w 25 z 30 zapytań. Flaga
`collapsed` wychodzi dla clamp3 i ngram, dla gradcos i graddot nie.

Decyzja dla B2. Plan mówi, że metoda z collapse wypada z rankingu niezależnie od testu top-20, ale
żaden z jego progów nie rozstrzyga tego przypadku. Dlatego stosuję własną regułę: metoda wypada, gdy r1
zostaje >= 0,5 także po centrowaniu i po standaryzacji kolumn. Tej reguły nie ma w ARIA ani w planie.
Ustaliłem ją po policzeniu macierzy B1, więc nie była zapisana z góry. clamp3 wypada z rankingu.
Przekracza 0,5 w r1 surowym, po centrowaniu i po standaryzacji, a jego
pierwsza oś jest wspólna dla 29 z 30 zapytań. ngram zostaje w rankingu z adnotacją. Jego flaga
pochodzi ze skali jednej kolumny, a po standaryzacji r1 jest poniżej 0,5. Wyniki clamp3 z retrainingów
raportuję dalej jako opis, bez miejsca w rankingu.

Plan używa dwóch progów. "Podział pracy" pisze o kappa bliskim 1, a baza wiedzy o r1 powyżej 0,5.
ARIA nie podaje progu dla kappa, więc biorę r1 >= 0,5. kappa clamp3 wynosi 0,527 i jest najwyższa z
czterech metod, ale daleko jej do 1. Wariant `specific` z B2 nie zastępuje tej decyzji: collapse
dotyczy macierzy wyników B1, a `specific` spadku log p po retrainingu.

### krok 19: verdict

Kolejka z `PIECES=data/interim/generated.npy` zapisuje log p 100 utworów pod każdym przebiegiem
w `runs/<run_id>/logp_<hash>.npy`. `make verdict` czyta je przez `partb.logp_store.load_logp`
i zapisuje `results/b2/verdict.json` z rankingiem gradcos i ngram. clamp3 jest tam w polach
`excluded_methods` i `exclusion_reason`. `make verdict-all` liczy to samo z clamp3 i zapisuje
`results/b2/verdict_with_clamp3.json`, jako opis. Dla utworu `p = indices[i]` i metody m spadek to log p pod base
minus log p pod `top20-m-p<p>`. Ten sam spadek liczę dla każdego ukończonego R z `random.json`.
Specyfikacja z manifestu każdego przebiegu musi być taka sama jak w kolejce.

- Reguła na utwór: metoda wygrywa, gdy jej spadek przekracza średnią z n losowych o więcej niż k ich
  odchyleń, liczonych z ddof=1. `k = t_{n-1, 1-0,05/3} * sqrt(1 + 1/n)`, czyli jednostronny przedział
  predykcji na poziomie 0,05/3. Przy n=20 to 2,2944 * 1,0247 = 2,351, czyli `pi_threshold` 2,35
  z konfiguracji. Polecenie liczy k z n i przy n=20 sprawdza zgodność z `pi_threshold`. Przy 6
  losowych k wynosi 3,145, więc wynik z części losowych nie używa stałej 2,35.
- Bootstrap losuje naraz utwory i przebiegi losowe, `experiment.bootstrap_resamples` razy. Daje
  przedziały 95% średniej nadwyżki spadku nad losowymi, udziału wygranych, różnic par metod
  i udziału utworów bez zwycięzcy. Ranking idzie po średniej nadwyżce. Dwie metody różnią się tylko
  wtedy, gdy przedział ich różnicy nie zawiera zera.
- Wariant `raw` to reguła z planu. Wariant `specific` to ta sama reguła na spadku swoistym: spadek na
  utworze minus średni spadek na pozostałych 99 utworach w tym samym przebiegu, tak samo dla R.
  `off_target` podaje, o ile odchyleń losowych spadek poza utworem przekracza losowe. Wygrana tylko
  w `raw` znaczy, że retraining obniżył log p wszystkich utworów, a nie tego jednego.
- `refuting_result_holds` to warunek obalający z planu: na co najmniej 90% utworów żadna metoda
  nie wygrywa. `by_copy_flag` dzieli liczby na utwory z flagą B3 i bez niej.
- Utwory biorę w kolejności oceny, najdłuższy początek z przebiegami wszystkich metod. Wynik z mniej
  niż 20 utworów albo z mniej niż 20 losowych jest wstępny. Zapisuje się tylko z
  `ARGS="--allow-provisional"` i ma `"provisional": true`.

Dlaczego wariant `specific`. Każdy retraining obniża log p utworów base. Policzyłem to na 100 utworach
pod R1..R6: średni spadek przebiegu wynosi od 302 do 324 natów, średnio 312, a pod s1 z innym seedem
342. Spadki pod R korelują ze spadkiem pod s1 po utworach na 0,88 do 0,94, a między sobą na 0,89
do 0,92. Odchylenie po 6 R na utwór ma medianę 23,1 nata, zakres od 8,4 do 46,9. Reguła odejmuje
średnią z losowych, więc wspólny spadek znika tylko wtedy, gdy zbiór top-20 przesuwa trening tak
samo jak losowy. Metoda z hubami albo z utworami o dużej normie gradientu może przesunąć go mocniej
i wygrać w `raw` na wielu utworach bez atrybucji. Spadek swoisty to wychwytuje. Jego odchylenie po
6 R ma medianę 22,4 nata, prawie tyle samo co spadek surowy, więc kontrola nie zabiera mocy testu.

Wynik z 14.12.2026, ranking gradcos i ngram, 30 utworów, 20 losowych, k = 2,351, `provisional` false.
k zostaje policzone dla trzech metod z planu, bo regułę ustaliłem przed wynikami. Dla dwóch metod
byłoby niższe, więc to wybór ostrożny.

Wariant `raw`: na 26 z 30 utworów żadna metoda nie wygrywa, udział 0,867, przedział bootstrapu 0,733
do 0,967. Warunek obalający wymaga 0,9, więc formalnie nie zachodzi, ale 0,9 leży w przedziale.
Wygrane: gradcos na utworach 72 i 11, ngram na 11, 7 i 88. Wariant `specific`: 27 z 30 bez zwycięzcy,
udział 0,9, przedział od 0,733 do 1,0, więc tu warunek obalający zachodzi. Wygrane: gradcos na 72,
ngram na 11 i 88. Utwory 72, 11 i 88 wygrywają w obu wariantach.

Średnia nadwyżka spadku nad losowymi w `raw`: gradcos 10,9 nata, przedział od -0,4 do 22,0, ngram 8,0,
od -2,1 do 18,3. W `specific`: gradcos 8,8, od -1,4 do 19,2, ngram 5,3, od -2,8 do 13,6. Wspólny spadek
po usunięciu 20 utworów to ok. 313 natów na utwór, 0,31 nata na token, więc nadwyżka gradcos to ok. 3,5%
tego spadku. Wszystkie przedziały obejmują zero. Różnica gradcos minus ngram to 3,0 nata, od -11,6
do 16,9, w `specific` 3,6, od -9,0 do 15,5. Rankingu metod nie da się więc ustalić.

Z clamp3 w `verdict_with_clamp3.json` wynik jest taki sam jak policzony 7.12.2026 dla trzech metod.
clamp3 nie wygrywa w `raw` na żadnym utworze, więc `raw` się nie zmienia. W `specific` wygrywa na 9
i 86, stąd 25 z 30 bez zwycięzcy. Jego średnia nadwyżka w `raw` to -3,2 nata, od -14,3 do 8,1.

Ile wygranych daje sam przypadek. Test ma poziom 0,05/3 na metodę. Przy 2 niezależnych metodach utwór
ma zwycięzcę z prawdopodobieństwem 0,033, na 30 utworach średnio 1,0 utworu. P(co najmniej 3) wynosi
0,076, P(co najmniej 4) 0,016. Przy 3 metodach te liczby to 0,049, 1,5 utworu, 0,182 i 0,058.
Korelacja nadwyżek między metodami na utworach jest bliska zera, od -0,10 do 0,07, więc prawie tego
nie zmienia. Kalibrację reguły sprawdziłem na samych przebiegach losowych: każdy R_j przeciw pozostałym
19 wygrywa w 9 z 600 testów `raw`, 0,015, przy nominalnym 1/60. 4 utwory ze zwycięzcą w `raw` są więc
mało prawdopodobne pod samym przypadkiem, a 3 w `specific` mieszczą się w nim. Wygrane rozkładają się
na różne utwory i różne metody, a off-target poza utworem przekracza k tylko raz, gradcos na utworze 1.

B3 flaguje 2 ze 100 wygenerowanych utworów, 64 i 96. Żaden nie jest wśród 30 ocenianych, więc podział
`by_copy_flag` ma 0 utworów z flagą. Werdykt przeliczyłem drugi raz osobnym skryptem numpy, bez kodu
`verdict`: z, nadwyżki i wygrane zgadzają się co do bitu, listy usuniętych w manifestach są równe
`top20.json`, a sha256 modeli i log p zgadzają się z manifestami we wszystkich 113 przebiegach.

### B0: kontrola kodu gradientów

B0 liczy GradDot i GradCos z dattri 0.3.0 na benchmarku MAESTRO i porównuje LDS z tabelą 1 w ARIA.
B0 sprawdza kod dattri, a nie `partb.analysis.gradients`: liczy `TracInAttributor` dattri na
MusicTransformer. Zgodność z ARIA nie przenosi się więc sama na GradCos części B. Kod części B ma
własną kontrolę zapisaną w `results/b1/gradcos/meta.json`, opis w części B1.
To osobny projekt uv w `tools/b0` z dattri. Dane to `data/raw/dattri_benchmark` z pełnego `download`,
licencja CC BY-NC-SA 4.0. Katalog benchmarku i przebiegi lądują w `data/interim/b0/`, wynik
w `results/b0/b0.json`.

```sh
make b0-prepare
flock ~/code/siwy/scratch/gpu.lock make b0-run B0_METHOD=GradCos B0_PROJECTION=identity
flock ~/code/siwy/scratch/gpu.lock make b0-run B0_METHOD=GradDot B0_PROJECTION=identity
CUDA_VISIBLE_DEVICES= make b0-run B0_METHOD=GradCos B0_PROJECTION=default ARGS="--single-pass --device cpu"
make b0-report
```

`b0-prepare` trwa ok. 1,5 min. Przebieg `identity` to pełne gradienty, ok. 750 s na metodę i 14,55 GiB
pamięci GPU przy batchu 32. Batch 64 ze skryptu dattri nie mieści się w 16 GB. Projekcja `default`
to 512 wymiarów jak w skrypcie dattri, na CPU bez blokady GPU. Z `--single-pass` liczy obie metody
w jednym przejściu, 6985 s i 18,9 GB RAM. `b0-report` zbiera wszystkie przebiegi z `data/interim/b0/runs`.

W `b0.json` tabela `summary` ma `lds_mean`, `lds_sem` i `diff_vs_aria` dla każdej pary metody
i projekcji. Stan z 7.12.2026: projekcja 512 wymiarów daje GradDot 0,0870 i GradCos 0,1092 przy 0,089
i 0,112 w ARIA. Pełne gradienty, czyli `identity` z kroku 6 planu, dają 0,1226 i 0,1566, więc
nie odtwarzają ARIA. Liczby ARIA pochodzą z wersji z projekcją. Błąd standardowy średniej to ok. 0,011.
Opis jest w [tools/b0/README.md](tools/b0/README.md).

## Gdzie są wyniki

Dane leżą w `data/`, przebiegi w `runs/`. Oba katalogi są w `.gitignore`. Zmienne `PARTB_DATA_DIR`
i `PARTB_RUNS_DIR` przenoszą je gdzie indziej, na przykład na większy dysk.

Małe wyniki eksperymentu leżą w `results/` i idą do repozytorium, razem z `scores.npy` po 120 KB.
Opis plików jest w części Eksperyment. `results/b1/pieces.json` i `results/b1/<metoda>/top20.json`
commituję przed pierwszym retrainingiem top-20. Duże pliki pośrednie, czyli MIDI i embeddingi CLaMP 3,
log p utworów train z gate i przebiegi B0, leżą w `data/interim/`.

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
- `manifest.json`: hashe konfiguracji, danych i kodu, wersje torch i CUDA, nazwa karty, loss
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
- `make pieces`: 30 ocenianych utworów do `results/b1/pieces.json`.
- `make b3`: flaga kopii, wynik w `results/b3/`.
- `make queues-baseline`: `configs/runs/random.json`, `seed1.json` i `gate.json`.
- `make queues-top20`: `configs/runs/top20.json`, 90 przebiegów utwór po utworze.
- `make gate`: gate efektu i powtórzenie base run, wynik w `results/gate/effect.json`.
- `make ngram`, `make gradcos`, `make clamp3`: metody B1, wynik w `results/b1/<metoda>/`.
- `make audit`: skopiowane źródła w top-20 i huby list, wynik w `results/b1/audit.json`.
- `make collapse`: kappa, r1, r2:5 i p z ARIA dla czterech macierzy B1, wynik w `results/b1/collapse.json`.
- `make verdict`: krok 19, ranking gradcos i ngram, wynik w `results/b2/verdict.json`.
- `make verdict-all`: krok 19 z clamp3 jako opis, wynik w `results/b2/verdict_with_clamp3.json`.
- `make b0-prepare`, `make b0-run`, `make b0-report`: B0 w `tools/b0`, wynik w `results/b0/b0.json`.
- `make test-tools`: testy `tools/clamp3` i `tools/b0`, każde we własnym venv.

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
Na Macu 818 testów trwa ok. 55 s. Testy CUDA zajmują kartę, więc na wspólnym serwerze uruchom je
pod wspólną blokadą:

```sh
flock ~/code/siwy/scratch/gpu.lock make test-gpu
```

Samo `uv run pytest` bez `-m` uruchamia wszystkie testy, na maszynie z CUDA także testy `gpu`.

`tools/clamp3` i `tools/b0` mają własne testy i własne venv. Uruchamia je `make test-tools`.
Pierwsze uruchomienie tworzy oba venv przez `uv sync`, więc potrzebuje sieci. Test CLaMP 3
na prawdziwych wagach dochodzi z `CLAMP3_RAW_DIR`, opis w [tools/clamp3/README.md](tools/clamp3/README.md).

`make lint` musi przejść przed każdym commitem.

## Powtarzalność

Retraining ma powtórzyć base run co do bitu, poza usuniętymi utworami. Dlatego:

- `uv.lock` przypina wersje wszystkich bibliotek. Instaluj tylko przez `uv sync --locked`.
  Nie aktualizuj locka bez zgody zespołu, bo zmiana torch zmienia wyniki.
- Seedy są w konfiguracji: `train.seed` w `configs/experiment.toml`, `seed` każdego przebiegu
  w pliku kolejki, `split.seed` w `configs/data.toml`. Kolejność batchy zależy tylko od seedu
  i numeru epoki, nie od listy usuniętych utworów. Usunięte utwory zostają w batchu z wagą 0 w loss.
- `CUBLAS_WORKSPACE_CONFIG=:4096:8` jest potrzebne do deterministycznego cuBLAS. `python -m partb`
  ustawia tę zmienną sam, gdy jej brak. Nie musisz jej eksportować. Trening na CUDA przyjmuje tylko
  tę wartość, bo inny rozmiar workspace może zmienić algorytmy cuBLAS.
- `TRITON_DEFAULT_FP_FUSION=1` utrwala zachowanie Tritona 3.9, z którym zmierzyłem determinizm.
  `python -m partb` i sam trening ustawiają tę zmienną, gdy jej brak. Wartość 0 zmienia kernele,
  więc trening na CUDA jej nie przyjmuje.
- `train.deterministic = true` włącza `torch.use_deterministic_algorithms`, wyłącza TF32
  i cudnn.benchmark. Przy `compile = true` Inductor dostaje flagi `deterministic`
  i `fallback_random`. Z nimi torch.compile z flash SDPA daje te same bity w osobnych procesach.
- `train.grad_clip = 0` wyłącza gradient clipping. Z progiem 1,0 clipping działał co dwudziesty krok,
  prawie tylko w pierwszej epoce, a próg sprawiał, że usunięte utwory zmieniały skalę kroku. Bez progu
  trening jest stabilny i ma niższy val loss. AdamW nadal dzieli każdy krok przez średnią kwadratów
  całego gradientu, więc wkład pozostałych utworów nie jest dokładnie taki jak w base run. Tak samo
  działa każdy retraining bez części danych.
- `train.epochs = 20` wynika z próby na prawdziwych danych. Przy 10 epokach val loss jeszcze spadał,
  przy 30 i 40 model się przeucza. Jeden trening trwa około minuty na RTX 5080.
- Manifest przebiegu zapisuje hash konfiguracji, danych i kodu treningu, wersję torch i CUDA
  oraz nazwę karty. Kolejka nie pominie gotowego przebiegu z innym stanem. Staje z komunikatem,
  które pole się różni. Przebiegi z Maca i z serwera nie mieszają się.
- Konfiguracja i dane są zamrożone po commicie. Nowy zbiór danych rób w osobnym katalogu przez
  `PARTB_DATA_DIR`, nie przez `prepare --force`.

Gate przed eksperymentem: dokładne powtórzenie base run ma odtworzyć log p każdego utworu
z dokładnością do 1e-4 nata. `check-determinism` sprawdza to na danych syntetycznych. Na prawdziwych
danych przebieg base-repeat jest w `configs/runs/gate.json`, a różnicę log p liczy `make gate`.
Opis jest w części Eksperyment. Przy deterministycznym treningu różnica wychodzi 0.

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

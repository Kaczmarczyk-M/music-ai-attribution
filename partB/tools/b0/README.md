# B0: benchmark LDS dattri na MAESTRO

Krok 6 planu części B. Liczę GradDot i GradCos z dattri 0.3.0 na benchmarku
`maestro_musictransformer` i porównuję LDS z tabelą 1 w ARIA: GradDot 0,089, GradCos 0,112.
Jeśli wynik jest podobny, kod gradientów w dattri liczy to samo co u autorów benchmarku.

To osobny projekt uv. Ma własne `pyproject.toml` i `uv.lock`, bo dattri nie wchodzi do zależności
`partB`. torch to ten sam build co w `partB`, 2.15.0 z indeksu cu134 na Linuksie. dattri 0.3.0
nie wymaga konkretnej wersji torch, a ten build działa na RTX 5080.

## co liczy

- Model: MusicTransformer z dattri, 13,1 mln parametrów, checkpoint `models_full/0`.
- Zbiór treningowy: pierwsze 5000 okien po 256 tokenów z MAESTRO v2. Testowy: 178 wygenerowanych
  utworów. Liczba podzbiorów LDS: 50, każdy po 2500 okien.
- Strata: entropia krzyżowa ostatniego tokenu okna, kopia `loss_tracin` z
  `experiments/benchmark_result_mt.py` w dattri. Atrybucję liczy `TracInAttributor` z jednym
  checkpointem i wagą 1e-3, LDS liczy `dattri.metric.lds`.
- Dwie projekcje. `identity` to pełne gradienty bez losowej projekcji. `default` to domyślne
  ustawienia dattri: projekcja gaussowska do 512 wymiarów z macierzą losowaną na CPU. Tak liczy
  skrypt benchmarku dattri, który nie podaje `projector_kwargs`.

Każdy klucz `projector_kwargs` podaję jawnie. `TracInAttributor` robi `update` na słowniku
`DEFAULT_PROJECTOR_KWARGS` na poziomie modułu, więc pominięty klucz brałby wartość z poprzedniego
przebiegu w tym samym procesie. Każdy przebieg i tak idzie w osobnym procesie.

Domyślną projekcję liczę opcją `--single-pass`. `TracInAttributor` liczy gradienty testowe
od nowa dla każdego batcha treningowego i przy każdym buduje nowy projektor. Na CPU to 316
losowań macierzy 13,1 mln na 512 przy batchu 64. Zmierzyłem 266 s na batch treningowy, czyli
ok. 6 h na metodę. Ziarna projektora zależą tylko od `proj_seed`, numeru bloku i `ensemble_id`,
a okna testowe są stałe, bo każdy wygenerowany utwór ma dokładnie 257 tokenów. Dlatego
`--single-pass` woła te same funkcje gradientu z `AttributionTask` i ten sam `random_project`
raz na próbkę i liczy z tego obie metody. Zgodność z `TracInAttributor` dla obu projekcji
sprawdza test na małym modelu. Projekcja `identity` idzie zwykłą pętlą `TracInAttributor`,
bo 5000 pełnych gradientów zajęłoby 262 GB.

Jedna zmiana poza kodem dattri: `model.device` ustawiam na urządzenie przebiegu. dattri tworzy
model z `device='cpu'` i na tym urządzeniu powstaje maska przyczynowa. Liczb to nie zmienia.

## wynik 7.12.2026

Pełny wynik leży w `partB/results/b0/b0.json`. LDS to średnia po 178 utworach testowych,
błąd standardowy średniej ok. 0,011.

| metoda | default, 512 wymiarów | identity | ARIA, tabela 1 |
|---|---|---|---|
| GradDot | 0,0870 | 0,1226 | 0,089 |
| GradCos | 0,1092 | 0,1566 | 0,112 |

Domyślna projekcja odtwarza ARIA z dokładnością 0,003. Kod gradientów i LDS w dattri liczy więc
to samo co u autorów. Pełne gradienty dają LDS wyższy o 0,036 dla GradDot i 0,047 dla GradCos,
oba przy sparowanym SEM 0,009. Liczby ARIA pochodzą więc z wersji z projekcją.

Czego B0 nie sprawdza. B0 woła `TracInAttributor` z dattri ze stratą ostatniego tokenu
na MusicTransformer, a nie `partb.analysis.gradients`. Wynik mówi więc o kodzie dattri, nie o kodzie
GradCos części B. Do tego wersja `identity`, którą krok 6 planu każe porównać, nie odtwarza ARIA.
Zgodność daje dopiero projekcja 512 wymiarów. Kod gradientów części B ma osobną kontrolę w
`partB/results/b1/gradcos/meta.json`, pole `sanity`: początki 30 utworów train jako zapytania,
własny utwór pierwszy w 30 z 30 dla GradCos i GradDot.

## polecenia

Na serwerze GPU, w kopii tego katalogu w `~/code/siwy/scratch/b0/tool`:

```sh
export PATH=$HOME/.local/bin:$PATH
uv sync --locked
uv run python -m b0 prepare --raw <partB>/data/raw/dattri_benchmark --bench <bench>
flock ~/code/siwy/scratch/gpu.lock uv run python -m b0 run --bench <bench> --out-dir <runs> \
    --method GradCos --projection identity --device cuda --train-batch-size 32 --test-batch-size 32
uv run python -m b0 report --runs <runs> --bench <bench> --out <partB>/results/b0/b0.json
```

`prepare` buduje katalog w układzie, którego oczekuje `load_benchmark`, z lokalnych plików
`data/raw/dattri_benchmark`. Rozpakowuje checkpoint 0, kopiuje pliki LDS, rozpakowuje
wygenerowane utwory i przetwarza MAESTRO funkcją `prep_maestro_midi` z dattri. Trwa ok. 1,5 min.
Potem `load_benchmark` nie pobiera niczego z sieci. `run` sprawdza to przed startem.

`run` zapisuje `<metoda>_<projekcja>.json` z LDS, czasem, szczytem pamięci GPU, ustawieniami
i wersjami oraz macierz wpływu `<metoda>_<projekcja>_scores.npy` o kształcie [5000, 178].
Opcja `--fixed-windows` wyłącza losowe okna w zbiorach dattri, to tylko diagnostyka.

Rozmiar batcha nie zmienia wyniku poza zaokrągleniami, bo gradienty są liczone na próbkę.
Zmienia pamięć i czas, liczby są w wyniku. Batch 64 ze skryptu dattri przy `identity` nie mieści
się na RTX 5080: już pierwszy batch treningowy w `vmap(grad)` wyszedł poza 16 GB. Dlatego
`identity` liczę z batchem 32.

Domyślna projekcja nie potrzebuje GPU, więc idzie na CPU bez blokady GPU:

```sh
CUDA_VISIBLE_DEVICES="" uv run python -m b0 run --bench <bench> --out-dir <runs> --method GradCos \
    --projection default --single-pass --device cpu --train-batch-size 32 --test-batch-size 32
```

## testy

```sh
uv run pytest -q
uv run ruff check src tests
```

Testy idą na CPU bez sieci. Na małym MusicTransformer porównują GradDot i GradCos z dattri
z gradientami liczonymi ręcznie przez `backward`.

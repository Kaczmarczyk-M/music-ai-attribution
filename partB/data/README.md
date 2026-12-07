# Dane części B

Tu leżą dane części B. Instalacja i kolejność pracy są w [README.md](../README.md) części B.
Kod przetwarzania jest w `src/partb/data/`, ustawienia w `configs/data.toml`.
Zmienna `PARTB_DATA_DIR` przenosi cały katalog danych w inne miejsce, na przykład na większy dysk.
W repozytorium jest tylko ten plik. Katalogi niżej są w `.gitignore`.

| katalog | zawartość | usuwanie |
|---|---|---|
| `raw/` | pobrane pliki, po sprawdzeniu sha256 tylko do odczytu | nie, to oryginał |
| `interim/` | rozpakowane archiwum Lakh i pamięć podręczna wyników na plik | wolno, prepare odtworzy go z `raw/` |
| `processed/` | tokeny, lista utworów, manifest | tylko świadomie, zasady w części o niezmienności |

## polecenia

Wszystkie polecenia uruchamia się z katalogu `partB/`.

```sh
uv sync --locked
uv run python -m partb download --list
uv run python -m partb download --only lakh_clean_midi
uv run python -m partb stats
uv run python -m partb prepare
```

To samo przez make: `make download ARGS="--only lakh_clean_midi"`, `make stats`, `make prepare`.
Dane poza repozytorium:

```sh
export PARTB_DATA_DIR="$HOME/partb-data"
uv run python -m partb download --only lakh_clean_midi
uv run python -m partb prepare --workers 8
```

- `download` bez `--only` pobiera cały rejestr, razem 8 835 387 304 bajty. `du -sh data/raw` pokazuje 8,3G.
  Do prepare wystarczy `lakh_clean_midi`, 234 283 029 bajtów. `download --list` podaje rozmiary w MiB,
  więc ten plik ma tam 223,4 MiB.
  Plik, który już jest i ma dobre sha256, zostaje bez zmian. Przerwane pobieranie wznawia się z pliku
  `.part` przez nagłówek HTTP Range. Plik o złym rozmiarze albo złym sha256 nie trafia do `raw/`.
  Adresy w rejestrze muszą zaczynać się od https://, także po przekierowaniach. Wyjątek ma tylko
  `lakh_clean_midi`: hog.ee.columbia.edu podaje plik po http, a połączenie https zrywa na uzgadnianiu TLS.
  Ten plik chroni przypięte sha256 i rozmiar.
- `stats` liczy długości utworów w tokenach i liczbę grup dla E równego 1024, 2048, 4096, 8192
  i E z konfiguracji. Wypisuje tabelę i zapisuje `processed/stats.json`.
- `prepare` tworzy pliki w `processed/`. Gdy jest tam już `manifest.json`, kończy się błędem.
  `prepare --force` usuwa stary manifest i zapisuje dane od nowa.
- `prepare` i `stats` przyjmują `--workers N` i `--config PATH`. Domyślna liczba procesów to 8,
  a na maszynie z mniejszą liczbą rdzeni tyle, ile jest rdzeni. Opcja `-v` po nazwie komendy
  włącza logi debug i pełny ślad błędu, na przykład `uv run python -m partb prepare -v`.

## źródła i licencje

prepare używa tylko Lakh MIDI Dataset w wersji clean_midi. To 17256 plików MIDI w katalogach
`<artysta>/<tytuł>.mid`. Autor zbioru to Colin Raffel, licencja CC BY 4.0. Publikacja wyników wymaga
podania źródła: C. Raffel, "Learning-Based Methods for Comparing Sequences, with Applications to
Audio-to-MIDI Alignment and Matching", PhD thesis, Columbia University, 2016.

Pozostałe pozycje rejestru pobiera ten sam `download` dla innych etapów projektu. Karta zbioru dattri
na Hugging Face nie podaje licencji. Zbiór pochodzi z MAESTRO, więc traktujemy go jak MAESTRO:
CC BY-NC-SA 4.0, tylko do celów niekomercyjnych.

| nazwa | licencja | strona licencji | do czego |
|---|---|---|---|
| `lakh_clean_midi` | CC BY 4.0 | https://colinraffel.com/projects/lmd/#license | dane części B: train, val i held-out |
| `clamp3_code` | MIT | https://github.com/sanderwood/clamp3/blob/9016d2b0c8d12d1aa79c2e0ab201e6822bdc83a8/LICENSE | embeddingi CLaMP 3 i konwersja MIDI do MTF |
| `clamp3_c2_weights` | MIT | https://huggingface.co/sander-wood/clamp3 | embeddingi CLaMP 3 dla MIDI: checkpoint C2 |
| `xlm_roberta_base_model_safetensors` | MIT | https://huggingface.co/FacebookAI/xlm-roberta-base | CLaMP3Model ładuje XLM-R przed wczytaniem wag C2 |
| `xlm_roberta_base_config_json` | MIT | https://huggingface.co/FacebookAI/xlm-roberta-base | architektura modelu tekstowego CLaMP 3 |
| `xlm_roberta_base_sentencepiece` | MIT | https://huggingface.co/FacebookAI/xlm-roberta-base | AutoTokenizer w extract_clamp3.py |
| `xlm_roberta_base_tokenizer_json` | MIT | https://huggingface.co/FacebookAI/xlm-roberta-base | AutoTokenizer w extract_clamp3.py |
| `xlm_roberta_base_tokenizer_config` | MIT | https://huggingface.co/FacebookAI/xlm-roberta-base | AutoTokenizer w extract_clamp3.py |
| `maestro_v2_midi` | CC BY-NC-SA 4.0 | https://magenta.tensorflow.org/datasets/maestro | B0: dane treningowe benchmarku dattri |
| `dattri_generated_music` | jak MAESTRO, CC BY-NC-SA 4.0 | https://huggingface.co/datasets/trais-lab/dattri-benchmark | B0: 178 wygenerowanych utworów testowych |
| `dattri_maestro_mt_models_full` | jak MAESTRO, CC BY-NC-SA 4.0 | https://huggingface.co/datasets/trais-lab/dattri-benchmark | B0: 50 checkpointów MusicTransformer na pełnym zbiorze |
| `dattri_maestro_mt_models_half` | jak MAESTRO, CC BY-NC-SA 4.0 | https://huggingface.co/datasets/trais-lab/dattri-benchmark | B0: 50 modeli LDS, każdy na losowej połowie zbioru |
| `dattri_maestro_lds_indices` | jak MAESTRO, CC BY-NC-SA 4.0 | https://huggingface.co/datasets/trais-lab/dattri-benchmark | B0: indeksy treningowe 50 podzbiorów LDS |
| `dattri_maestro_lds_targets` | jak MAESTRO, CC BY-NC-SA 4.0 | https://huggingface.co/datasets/trais-lab/dattri-benchmark | B0: wartości docelowe LDS na 178 utworach testowych |

Adresy plików, rozmiary i sumy są w `src/partb/data/registry.py`. `download` sprawdza każdy plik z tą tabelą.

| nazwa | plik w raw/ | bajty | sha256 |
|---|---|---|---|
| `lakh_clean_midi` | `lakh/clean_midi.tar.gz` | 234283029 | `de1bb64cbc0cf35545a05b5c3e786aa6890cfa144edffc4b827ff41bf8c33dc5` |
| `clamp3_code` | `clamp3/clamp3-9016d2b0c8d12d1aa79c2e0ab201e6822bdc83a8.tar.gz` | 711663 | `e0bca323061189908eadea24f8b50534bf9899865a778e1039c308ff91d4679c` |
| `clamp3_c2_weights` | `clamp3/weights/weights_clamp3_c2_h_size_768_t_model_FacebookAI_xlm-roberta-base_t_length_128_a_size_768_a_layers_12_a_length_128_s_size_768_s_layers_12_p_size_64_p_length_512.pth` | 2518324732 | `e6fb0d139b24a1ec20836bb65bd652303d570ea9af2cddb20a1fc161421d64af` |
| `xlm_roberta_base_model_safetensors` | `clamp3/xlm-roberta-base/model.safetensors` | 1115567652 | `6fd4797bc397c3b8b55d6bb5740366b57e6a3ce91c04c77f22aafc0c128e6feb` |
| `xlm_roberta_base_config_json` | `clamp3/xlm-roberta-base/config.json` | 615 | `d66ed8cd4f2a93b358c245e50736fa389ed4f35c0bae7aad0b32abb20c62b579` |
| `xlm_roberta_base_sentencepiece` | `clamp3/xlm-roberta-base/sentencepiece.bpe.model` | 5069051 | `cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865` |
| `xlm_roberta_base_tokenizer_json` | `clamp3/xlm-roberta-base/tokenizer.json` | 9096718 | `a898ea75433890f6610f4e470b8ebeb0c21dce5c8dd61f892eb09eb5919d2e2c` |
| `xlm_roberta_base_tokenizer_config` | `clamp3/xlm-roberta-base/tokenizer_config.json` | 25 | `994f46754c5bf4014f1aa92d34b1374319c3a6b3f702105cd5b742beaecd18ce` |
| `maestro_v2_midi` | `dattri_benchmark/maestro-v2.0.0-midi.zip` | 59243107 | `ec2cc9d94886c6b376db1eaa2b8ad1ce62ff9f0a28b3744782b13163295dadf3` |
| `dattri_generated_music` | `dattri_benchmark/generated_music.zip` | 94154 | `119f81aeaf6fb915037b92260211a36942eed0865f91c0b14860802cdaeab948` |
| `dattri_maestro_mt_models_full` | `dattri_benchmark/maestro_musictransformer_full.zip` | 2446567487 | `63999749487c33464982d9811cb7d66ae52e35101b073f66d291b6f39e4a1b57` |
| `dattri_maestro_mt_models_half` | `dattri_benchmark/maestro_musictransformer_half.zip` | 2445391057 | `2fdb74d09836b08af4ab5040688b13669a821dac78a58b2d7c161833ffbb6361` |
| `dattri_maestro_lds_indices` | `dattri_benchmark/lds/indices_lds.pt` | 1001200 | `efcf6980c210f9e4a25a88c58b13ac96cb2c0b4ef6d55a51f02a7374a44412b5` |
| `dattri_maestro_lds_targets` | `dattri_benchmark/lds/target_values_lds.pt` | 36814 | `3abce0fb92f0c0f842a0e6d91b6f054898147bae49e8ce892bcad41360ba063d` |

## jak powstaje processed/

1. Archiwum. prepare porównuje rozmiar i sha256 pliku `raw/lakh/clean_midi.tar.gz` z rejestrem.
   Rozpakowuje go raz do `interim/lakh_clean_midi-de1bb64cbc0c/`. Odrzuca elementy ze ścieżką
   bezwzględną, z `..` i linki prowadzące poza ten katalog. Znacznik `.partb_extracted.json` ma sha256
   każdego rozpakowanego pliku. Każdy następny przebieg porównuje z nim pliki w interim.
2. Skan. Plik `clean_midi/<artysta>/<tytuł>.mid` to jeden rekord. Inne pliki, na przykład `out.txt`
   i `Queen/temp2.wav`, trafiają do `sources.csv` ze statusem `skipped`.
3. Grupy artysta/tytuł. Klucz to artysta i tytuł po normalizacji NFC i casefold, ze zwiniętymi spacjami.
   Końcówka `.N` w nazwie pliku znika, gdy w katalogu artysty jest plik bez niej.
   `Song.1.mid` i `Song.mid` to więc jedna grupa.
4. Treść. symusic wczytuje plik, nuty perkusji odpadają. Start i długość każdej nuty idą na siatkę
   24 kroków na ćwierćnutę, a start liczy się od pierwszej nuty. Hash treści to sha256 posortowanych
   trójek start, wysokość, długość. Tempo, głośność, program i podział na ścieżki go nie zmieniają.
   Plik z mniej niż 64 nutami nie dostaje hasha.
5. Łączenie. Grupy o wspólnym hashu treści łączy union-find. Gdy `dedup.merge_artist_aliases`
   jest włączone, a domyślnie jest, union-find łączy też grupy o tym samym kluczu aliasu.
   Klucz aliasu to słowa nazwy artysty bez "the" w kolejności alfabetycznej i tytuł bez interpunkcji,
   spacji i dopisków w nawiasach. Tak łączą się "Jackson Michael" i "Michael Jackson",
   "The Beatles" i "Beatles", "Rock 'n Me" i "Rock'n Me". Łączenie jest przechodnie.
   Numer grupy, na przykład `g00042`, wynika z kolejności najmniejszego klucza nazwy w grupie.
6. Progi `[filter]`. Plik musi mieć od 64 do 200000 nut i kończyć się przed 20000 ćwierćnutą.
   Inaczej dostaje status `too_few_notes`, `too_many_notes` albo `too_long`.
7. Tokenizacja. MidiTok REMI z ustawieniami `[tokenizer]`. Perkusja odpada. Nuty pozostałych ścieżek
   idą do jednej ścieżki z programem 0, więc w sekwencji nie ma tokenów Program. Nie ma też tokenów
   Tempo i TimeSig. Głośność zostaje w 32 przedziałach. Tokeny specjalne PAD, BOS i EOS mają id 0, 1 i 2.
   Zapisane tokeny nie zawierają żadnego z nich. Słownik ma 283 tokeny.
   `configs/data.toml` podaje każde pole TokenizerConfig, bo MidiTok 3.1.0 zmienił wartości domyślne.
   Tokenizer nie powstanie, gdy zainstalowany MidiTok ma inne pola niż konfiguracja albo po cichu
   ustawił którąś wartość inaczej.
8. Reprezentant, bliskie duplikaty i podział według reguł z trzech następnych części.
9. Zapis. Pierwsze E tokenów reprezentanta trafia do wiersza `<split>.npy`. Każdy plik zapisuje się
   atomowo, manifest na końcu.

Wyniki na plik trafiają do `interim/cache/*.jsonl`, jeden wiersz na plik MIDI. Nazwa pliku cache
zawiera hash ustawień, od których wynik zależy, i wersje bibliotek. Przerwany prepare albo stats
wznawia się od ostatniego zapisanego wiersza. Zmiana ustawień zaczyna nowy plik cache.

## reguła reprezentanta

Reprezentant grupy to pierwszy plik w kolejności rosnącej `relpath`, który się wczytał, przeszedł progi
`[filter]`, dał się stokenizować i ma co najmniej E tokenów. E to `units.tokens_per_unit`, domyślnie 4096.
Kolejność to zwykłe porównanie napisów w Pythonie, więc `Song.1.mid` jest przed `Song.mid`.
Grupa bez takiego pliku nie wchodzi do podziału.

## reguła bliskich duplikatów

Hash treści łączy tylko identyczne nuty. Ta sama aranżacja pod dwoma artystami z drobną zmianą
ma inny hash. W próbnym przebiegu z 2026-12-04 były dwie takie pary wśród 1500 wybranych utworów:
"Missionary Man" Eurythmics i Annie Lennox, oba w train, z tymi samymi tokenami po przesunięciu
o jeden token, oraz "Gershwin Medley" Modern Jazz Quartet w train i "Our Love Is Here to Stay"
Oscara Petersona w val, zgodne na 4088 z 4096 pozycji.

Dla każdego utworu liczy się zbiór n-gramów jego pierwszych E tokenów, n to `dedup.near_duplicate_ngram`,
domyślnie 32. Udział pary to liczba wspólnych n-gramów podzielona przez rozmiar mniejszego zbioru.
Para z udziałem co najmniej `dedup.near_duplicate_threshold`, domyślnie 0,5, to bliskie duplikaty.
Przesunięcie o kilka tokenów nie zmienia udziału, bo n-gram nie ma pozycji. W próbie obie pary miały
udział 0,94 i 1,0, a żadna inna para z 1500 utworów nie doszła do 0,25.

Każdy pominięty utwór trafia do `near_duplicates.csv` razem z utworem, który został, i udziałem.
Liczba pominiętych jest w `manifest.json` jako `counts.near_duplicates_dropped`.

## reguła podziału

Grupy z reprezentantem są posortowane po numerze grupy. Ich kolejność wyznacza
`numpy.random.default_rng(seed).permutation`, a seed pochodzi z `[split]`, domyślnie 20261204.
prepare idzie po tej kolejności i pomija grupę, której utwór jest bliskim duplikatem grupy już wybranej.
Pierwsze `n_train` wybranych grup trafia do train, następne `n_val` do val, następne `n_heldout` do heldout.
Domyślnie to 1000, 100 i 400. Reszta grup zostaje poza zbiorem. Tokenizuje się tylko tyle grup,
ile potrzeba do zebrania 1500 utworów. Bez bliskich duplikatów podział jest taki sam jak bez tej reguły.
Każda grupa jest w najwyżej jednym podziale, więc pliki z tymi samymi nutami nie trafiają jednocześnie
do train i heldout.

## pliki w processed/

| plik | zawartość |
|---|---|
| `train.npy`, `val.npy`, `heldout.npy` | uint16, kształt [N, E]. Wiersz to pierwsze E tokenów reprezentanta, bez BOS i EOS |
| `units.csv` | kolumny `unit_id,split,row,group_id,artist,title,source_relpath,source_sha256,n_tokens_full`. `row` to numer wiersza w `<split>.npy`. `unit_id` to numer grupy, unikalny w całym zbiorze. `n_tokens_full` to długość całego pliku w tokenach |
| `vocab.json` | `vocab_size`, `pad_id`, `bos_id`, `eos_id` |
| `tokenizer.json` | zapis tokenizera MidiTok. Wczytuje go `miditok.REMI(params="tokenizer.json")` |
| `sources.csv` | każdy plik z archiwum: artysta, tytuł, sha256, grupa, status, liczba nut, koniec w ćwierćnutach, liczba tokenów, treść błędu |
| `near_duplicates.csv` | kolumny `dropped_group_id,dropped_relpath,kept_group_id,kept_relpath,shared_fraction`. Pominięte bliskie duplikaty |
| `manifest.json` | sha256 i rozmiar każdego pliku powyżej, kształt tablic, cała konfiguracja danych i jej hash, liczności, źródło, commit gita, wersje bibliotek, data utworzenia, reguły reprezentanta, bliskich duplikatów i podziału |
| `stats.json` | wynik `stats`. Nie wchodzi do manifestu |

Statusy w `sources.csv`: `ok`, `load_error`, `too_few_notes`, `too_many_notes`, `too_long`,
`tokenize_error`, `skipped`. Przy każdym błędzie kolumna `error` ma typ wyjątku i jego treść.
Core czyta tylko pliki .npy, `units.csv`, `vocab.json` i `manifest.json`. Każdy z nich sprawdza
z sha256 w manifeście, zanim go użyje.

## niezmienność danych

- `raw/` to oryginał. Pobrany plik po sprawdzeniu sha256 dostaje prawa 0444. `download` nie nadpisuje
  pliku o innym sha256. Zgłasza błąd, a plik trzeba sprawdzić i usunąć ręcznie.
- `interim/` wolno usunąć w każdej chwili. prepare odtworzy go z `raw/`. Pliki z interim przed użyciem
  są porównywane z sumami ze znacznika rozpakowania.
- `processed/` po prepare się nie zmienia. Pliki mają prawa 0444, a ich sha256 są w manifeście.
  Wyjątek to `stats.json`. Każdy `stats` zapisuje go od nowa i nie ma go w manifeście.
  Przebieg treningowy zapisuje sha256 manifestu danych, na których się uczył. Nowy zbiór, na przykład
  z innym E, robi się w osobnym katalogu przez `PARTB_DATA_DIR`. `prepare --force` nadpisuje dane
  w miejscu i zmienia sha256 manifestu, więc stare przebiegi przestają pasować do danych.
- To samo archiwum, ta sama konfiguracja i te same wersje bibliotek dają te same pliki danych
  w `processed/`, z tymi samymi sha256. Dwa niezależne przebiegi z 2026-12-04 dały identyczne pliki.
  W `manifest.json` różnią się `created_utc` oraz `git.commit` i `git.dirty`, gdy klony są w innym stanie.
  sha256 samego manifestu różni się więc między klonami. Przebieg zapisuje właśnie ten hash, dlatego
  przebiegi z danymi przygotowanymi w innym klonie nie mieszają się z Twoimi.

## przebieg na pełnym archiwum

Serwer GPU, 2026-12-04, 8 procesów, konfiguracja domyślna, MidiTok 3.1.1, symusic 0.6.0.
stats od zera trwał 32 s, prepare od zera 34 s, prepare z gotowym cache 4 s.
Przerwany stats wznowił się od 6912 zapisanych wyników z 17023 i dał ten sam stats.json.

| wielkość | wartość |
|---|---|
| pliki .mid | 17256, każdy o innym sha256 |
| pominięte przy skanowaniu | 3: `out.txt`, `err.txt`, `Queen/temp2.wav` |
| `load_error` | 224, symusic odrzuca na przykład velocity=158, program=192 albo uszkodzony nagłówek |
| `too_few_notes` i `too_long` | 8 i 1 |
| grupy artysta/tytuł | 10283 |
| grupy po łączeniu treści | 9979 |
| grupy po łączeniu treści i aliasów | 9776 |
| długość pliku w tokenach | mediana 9058, p05 3579, p95 18683, maksimum 102651 |

| E | grupy z reprezentantem | mediana długości reprezentanta |
|---|---|---|
| 1024 | 9680 | 8890 |
| 2048 | 9569 | 8959 |
| 4096 | 8987 | 9298 |
| 8192 | 5904 | 11539 |

Podział potrzebuje 1500 grup. Przy E=4096 kwalifikuje się 8987. Pierwsze 4096 tokenów utworu
to mediana 49 taktów, p10 31, p90 81. Tokeny Velocity to 29% wszystkich tokenów.

## znane ograniczenia

- Łączenie treści łapie tylko identyczne nuty po kwantyzacji. Prawie identyczne utwory odrzuca dopiero
  reguła bliskich duplikatów, i to tylko wśród utworów branych do podziału. Grupy nie łączą się przez nią,
  więc `sources.csv` i `stats` jej nie uwzględniają. Klucz aliasu łapie tylko te same słowa
  w nazwie artysty. "Sinatra" i "Frank Sinatra" albo "Alan Parsons" i "The Alan Parsons Project"
  łączą się więc tylko przy identycznych nutach. Prosta heurystyka znajduje w całym archiwum 90 takich
  par grup o tym samym tytule. W przebiegu z 2026-12-04 wśród wybranych utworów są 2 takie pary,
  obie w tym samym podziale.
- Cover innego wykonawcy to osobna grupa. W przebiegu z 2026-12-04 10 utworów z heldout ma w train utwór
  o tym samym znormalizowanym tytule. Część to różne piosenki o tym samym tytule, część to covery,
  na przykład "Johnny B. Goode" Scorpions w heldout i Elvisa Presleya w train.
- 317 grup ma pliki różnych artystów. Część to aliasy, część błędne etykiety w samym Lakh.
  "Weird Al" Yankovic, Amish Paradise, i Coolio, Gangsta's Paradise, mają tu te same nuty.
- 224 pliki, czyli 1,3% archiwum, nie przechodzą przez parser symusic. Lista jest w `sources.csv`.
- Adresy plików dattri wskazują gałąź main na Hugging Face. Zmiana pliku po stronie serwisu skończy
  się błędem sha256 przy pobieraniu, a rejestr trzeba będzie zaktualizować.

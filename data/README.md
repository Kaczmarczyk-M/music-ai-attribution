# Dane

Dane nie są w repo. Kod oczekuje układu `data/FakeMusicCaps/<klasa>/<caption_id>.wav`, gdzie klasy to `real` i `TTM01_MusicGen` … `TTM05_Mustango`.

## 1. Klipy wygenerowane (5 × 5521, 16 kHz mono)

```bash
python scripts/download_fakemusiccaps.py
```

Skrypt:

- pobiera `FakeMusicCaps.zip` z Zenodo: rekord [15063698](https://zenodo.org/records/15063698), najnowsza wersja rekordu 13732524 [FMC24]; 12,9 GB, z możliwością wznawiania;
- sprawdza md5 (`db418dc95ab7dc378a55f29d6021fd66`);
- rozpakowuje dane, zmieniając nazwy folderów:

| folder w archiwum | klasa w kodzie |
|---|---|
| `MusicGen_medium` | `TTM01_MusicGen` |
| `musicldm` | `TTM02_MusicLDM` |
| `audioldm2` | `TTM03_AudioLDM2` |
| `stable_audio_open` | `TTM04_StableAudio` |
| `mustango` | `TTM05_Mustango` |

Lokalne dane, na których policzono `results/osoba2`, są zgodne z tym archiwum. Sprawdzone przez CRC 25 losowych klipów.

## 2. Klipy real (MusicCaps z YouTube)

Archiwum z Zenodo nie zawiera klipów real. To 10-sekundowe fragmenty MusicCaps pobrane z YouTube (AAC/Opus, 44,1 lub 48 kHz). Kod resampluje je do 16 kHz.

- Lista użytych klipów: `data/real_caption_ids.txt`, 5237 unikalnych `caption_id` (ytid z MusicCaps).
- Pliki: `data/FakeMusicCaps/real/<ytid>.wav`, fragment `start_s`–`end_s` z [MusicCaps](https://huggingface.co/datasets/google/MusicCaps).
- Część filmów mogła zniknąć z YouTube, więc ponowne pobranie może dać mniej klipów.

> ⚠ **Zbiór oczyszczony 15.12.2026.** Usunięto 147 kopii `<ytid> 2.wav` i 1420 fake'ów (284 opisy × 5), których klipu real nie ma na YouTube. Zostaje 5237 klipów na klasę, razem 31 422. Lista: `data/removed_clips.txt`. `load_meta` pomija te pliki także wtedy, gdy są na dysku. **Wyniki i modele w `results/` sprzed tej daty policzono na starym zbiorze (32 989 klipów).**

## 3. Cache (Google Drive)

Fakeprinty wszystkich klipów liczą się od zera kilka minut, a wymagają pełnych danych (26 GB). Dlatego cache jest na Drive:

| plik | rozmiar | sha256 | link |
|---|---|---|---|
| `X_fakeprint_nfft16384_win200_1000-7000.npy` | 737 MB | `67eeab64e1b0c83540bcf51ffce49bdc03c149ba639a12ea5ace02c7dfa34509` | https://drive.google.com/drive/folders/1BNRNqiZERgu4Ken1ZN8-EjK2XIgBshOO |

Plik trzeba umieścić w `results/osoba2/`. Wiersze są w kolejności `x5.data.load_meta()`, czyli 31 422 klipy. Poprzednia wersja (32 989 klipów) jest na Drive w podfolderze `stare_32989_klipow/`.

```bash
shasum -a 256 results/osoba2/X_fakeprint_nfft16384_win200_1000-7000.npy
```

Cache okien audio dla D1 (`audio_win5s_from2.5s.npy`, 9,4 GB) nie jest udostępniany. Notebook policzy go sam przy pierwszym uruchomieniu.

**Cache po kodeku YouTube (A1, krok 6b).** Te same tablice z fake'ami zakodowanymi jak klip real o tym samym opisie
(`x5/codec.py`; klipy real bez zmian). Tworzy je `python -m x5.a1 codec-cache` (ok. 12 min na 8 rdzeniach, wymaga
pełnych danych i ffmpeg); to ten sam cache co w `results/experiments/codec_cache.json`, po wycięciu usuniętych wierszy.

| plik | rozmiar | sha256 |
|---|---|---|
| `X_fakeprint_nfft16384_win200_1000-7000_yt.npy` | 737 MB | `bd54bd3ca75b9c197f296569b2b124faa6779e5b44e6f7e044136582410b88e1` |
| `audio_win5s_from2.5s_yt.npy` | 9,4 GB | `f8e1166964551d13c3e0713f03197c9c4c2d5d89d06c84dd038300a5afa6c5f4` |

Fakeprinty `_yt` są na Drive w tym samym folderze co fakeprinty z tabeli wyżej i też trafiają do `results/osoba2/`.
Okna audio `_yt` nie są udostępniane.

Wynik kodeka zależy od wersji ffmpeg (cache policzony z ffmpeg 9.0.2; polecenia A1 przyjmują tylko tę wersję), więc sha256 innej maszyny może się różnić.

## 4. Podział (K1)

Podział ustala reguła hash i to jest wersja ostateczna K1. Pliku `contracts/splits.csv` nie będzie.

Reguła to `x5.data.split_of`: md5 z `caption_id` mod 10. Wynik 0–6 daje train, 7 daje val, 8–9 daje test. Klip real i jego pięć fake'ów mają ten sam `caption_id`, więc zawsze trafiają do tego samego splitu i opis nie przecieka między splitami. Wynik nie zależy od maszyny ani od kolejności plików.

Dla 5237 klipów real z `data/real_caption_ids.txt` reguła daje 3670 train, 536 val i 1031 test, czyli 70,1%, 10,2% i 19,7%.

Dlaczego bez pliku: `load_meta` przełącza się na `contracts/splits.csv`, gdy ten istnieje, i wymaga wiersza dla każdego klipu. Reguła hash daje ten sam podział bez pliku, który trzeba pilnować.

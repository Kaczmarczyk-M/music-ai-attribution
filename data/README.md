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

> ⚠ W lokalnym katalogu `real/` było dodatkowo 147 plików `<ytid> 2.wav`. To bajtowo identyczne kopie z macOS. Wyniki w `results/osoba2` policzono razem z nimi (5384 klipy real). Wpływ na wyniki jest pomijalny: AUC zmienia się o ≤ 0,0001, FPR o ≤ 0,006. Przy nowym liczeniu kopie należy pominąć: `load_meta(..., drop_copies=True)`.

## 3. Cache (Google Drive)

Fakeprinty wszystkich klipów liczą się od zera kilka minut, a wymagają pełnych danych (26 GB). Dlatego cache jest na Drive:

| plik | rozmiar | sha256 | link |
|---|---|---|---|
| `X_fakeprint_nfft16384_win200_1000-7000.npy` | 773 MB | `afb5f75aa4cdc5716233464eec1be5f83eb71906d04964cea84e3bdbf7ec6bd0` | https://drive.google.com/drive/folders/1BNRNqiZERgu4Ken1ZN8-EjK2XIgBshOO |

Plik trzeba umieścić w `results/osoba2/`. Wiersze są w kolejności `x5.data.load_meta()` (bez `drop_copies`), czyli 32 989 klipów.

```bash
shasum -a 256 results/osoba2/X_fakeprint_nfft16384_win200_1000-7000.npy
```

Cache okien audio dla D1 (`audio_win5s_from2.5s.npy`, 9,8 GB) nie jest udostępniany. Notebook policzy go sam przy pierwszym uruchomieniu.

**Cache po kodeku YouTube (A1, krok 6b).** Te same tablice z fake'ami zakodowanymi jak klip real o tym samym opisie
(`x5/codec.py`; klipy real bez zmian). Tworzy je `python -m x5.a1 codec-cache` (ok. 12 min na 8 rdzeniach, wymaga
pełnych danych i ffmpeg); sha256 zapisane w `results/experiments/codec_cache.json`.

| plik | rozmiar | sha256 |
|---|---|---|
| `X_fakeprint_nfft16384_win200_1000-7000_yt.npy` | 773 MB | `793c5c9791454893d2aa210cb6f366d42d72f4f60162d2f29c63121e51b13046` |
| `audio_win5s_from2.5s_yt.npy` | 9,8 GB | `a0de0913842c3aed1a2dba03622808b100bff825efe8b284ed5a52fde8a980b5` |

Wynik kodeka zależy od wersji ffmpeg (cache policzony z ffmpeg 9.0.2), więc sha256 innej maszyny może się różnić.

## 4. Podział (K1)

Podział ustala reguła hash i to jest wersja ostateczna K1. Pliku `contracts/splits.csv` nie będzie.

Reguła to `x5.data.split_of`: md5 z `caption_id` mod 10. Wynik 0–6 daje train, 7 daje val, 8–9 daje test. Klip real i jego pięć fake'ów mają ten sam `caption_id`, więc zawsze trafiają do tego samego splitu i opis nie przecieka między splitami. Wynik nie zależy od maszyny ani od kolejności plików.

Dla 5237 klipów real z `data/real_caption_ids.txt` reguła daje 3670 train, 536 val i 1031 test, czyli 70,1%, 10,2% i 19,7%.

Dlaczego bez pliku: `load_meta` przełącza się na `contracts/splits.csv`, gdy ten istnieje, i wymaga wiersza dla każdego klipu. Lokalne kopie `<ytid> 2.wav` mają własny `caption_id`, więc plik musiałby je wymieniać, inaczej `load_meta` przerywa na asercji. Reguła hash daje ten sam podział bez pliku, który trzeba pilnować.

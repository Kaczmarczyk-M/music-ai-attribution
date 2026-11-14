"""Pobiera wygenerowane klipy FakeMusicCaps z Zenodo i układa je jak w notebooku Osoby 2.

    python scripts/download_fakemusiccaps.py                    # pobranie (12,9 GB) + md5 + rozpakowanie
    python scripts/download_fakemusiccaps.py --zip ~/FakeMusicCaps.zip   # już pobrany plik

Źródło: Zenodo, rekord 15063698 (najnowsza wersja rekordu 13732524, [FMC24]), plik FakeMusicCaps.zip,
md5 db418dc95ab7dc378a55f29d6021fd66. Lokalne dane Osoby 2 są z tym plikiem zgodne (CRC 25 losowych klipów).
Wynik: data/FakeMusicCaps/TTM0x_<generator>/<caption_id>.wav, po 5521 klipów (16 kHz mono).
Klipy real (MusicCaps z YouTube) nie są w tym archiwum: data/README.md.
"""
import argparse
import hashlib
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://zenodo.org/api/records/15063698/files/FakeMusicCaps.zip/content"
MD5 = "db418dc95ab7dc378a55f29d6021fd66"
SIZE = 12_889_873_014
FOLDERS = {   # folder w archiwum → klasa w notebooku
    "MusicGen_medium": "TTM01_MusicGen",
    "musicldm": "TTM02_MusicLDM",
    "audioldm2": "TTM03_AudioLDM2",
    "stable_audio_open": "TTM04_StableAudio",
    "mustango": "TTM05_Mustango",
}
N_PER_GEN = 5521
ROOT = Path(__file__).resolve().parents[1]


def download(dst: Path):
    """Pobieranie z wznawianiem (nagłówek Range), gdy plik częściowy już istnieje."""
    have = dst.stat().st_size if dst.exists() else 0
    if have >= SIZE:
        return
    req = urllib.request.Request(URL, headers={"Range": f"bytes={have}-"} if have else {})
    with urllib.request.urlopen(req, timeout=60) as r, open(dst, "ab" if have else "wb") as f:
        if have and r.status != 206:      # serwer zignorował Range: zaczynamy od zera
            f.truncate(0)
            have = 0
        done = have
        while chunk := r.read(1 << 22):
            f.write(chunk)
            done += len(chunk)
            print(f"\r{done / 1e9:6.2f} / {SIZE / 1e9:.2f} GB", end="", file=sys.stderr)
    print(file=sys.stderr)


def md5sum(path: Path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def extract(zip_path: Path, out: Path):
    n = {c: 0 for c in FOLDERS.values()}
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            parts = info.filename.split("/")
            if len(parts) != 2 or parts[0] not in FOLDERS or not parts[1].endswith(".wav"):
                continue                   # pomija __MACOSX/ i katalogi
            cls = FOLDERS[parts[0]]
            dst = out / cls / parts[1]
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not (dst.exists() and dst.stat().st_size == info.file_size):
                with z.open(info) as src, open(dst, "wb") as f:
                    shutil.copyfileobj(src, f, 1 << 20)
            n[cls] += 1
    for cls, k in n.items():
        print(f"{cls:18s} {k} klipów" + ("" if k == N_PER_GEN else f"  ⚠ oczekiwano {N_PER_GEN}"))
    return n


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", type=Path, default=ROOT / "data" / "FakeMusicCaps.zip")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "FakeMusicCaps")
    ap.add_argument("--skip-md5", action="store_true")
    ap.add_argument("--expect-md5", default=MD5, help=argparse.SUPPRESS)   # do testów na małym archiwum
    a = ap.parse_args(argv)

    a.zip.parent.mkdir(parents=True, exist_ok=True)
    if a.expect_md5 == MD5:
        download(a.zip)
    if not a.skip_md5:
        got = md5sum(a.zip)
        if got != a.expect_md5:
            raise SystemExit(f"md5 się nie zgadza: {got} (oczekiwano {a.expect_md5}). Usuń {a.zip} i pobierz ponownie.")
        print("md5 OK")
    extract(a.zip, a.out)
    print(f"Gotowe: {a.out}. Archiwum {a.zip} można usunąć.")


if __name__ == "__main__":
    main()

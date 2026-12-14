"""Polecenia A1, w kolejności uruchamiania (szczegóły: python -m x5.a1 <polecenie> --help):

    codec-cache    fake'i przez kodek YouTube → results/osoba2/*_yt.npy
    codec-check    D0 i D1 na fake'ach po kodeku: czy piki przeżywają kodek i czy D1 trzyma się kodeka
    profiles       mapy atrybucji (IG, Grad-CAM, okluzja, DeepLIFT) jako profile częstotliwości + kontrola wag losowych
    mass           test masy na wspólnej siatce częstotliwości dla wszystkich detektorów i metod
    interventions  notch, przesunięty notch, kodeki, prędkość; klipy real na siatce każdego generatora
    notch-did      efekt notcha względem kontroli na klipach real (różnica różnic)
    table          tabela A1: test masy + interwencje → który z czterech wyników wyszedł dla detektora i generatora
    hum            kontrola: czy klipy real mają przydźwięk sieci 50/60 Hz, który leży na siatkach 50 i 100 Hz
"""
import importlib
import sys

COMMANDS = {
    "codec-cache": "codec_cache",
    "codec-check": "codec_check",
    "profiles": "profiles",
    "mass": "mass",
    "interventions": "interventions",
    "notch-did": "notch_did",
    "table": "notch_did:table_main",
    "hum": "hum",
}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in ("-h", "--help") or argv[0] not in COMMANDS:
        print(__doc__)
        return 0 if argv and argv[0] in ("-h", "--help") else 2
    mod, _, fn = COMMANDS[argv[0]].partition(":")
    module = importlib.import_module(f".{mod}", __package__)
    return getattr(module, fn or "main")(argv[1:])


if __name__ == "__main__":
    sys.exit(main())

"""Polecenia A2 (szczegóły: python -m x5.a2 <polecenie> --help):

    logo        leave-one-generator-out na wieloklasowym detektorze: dokąd idą klipy pominiętego generatora
                i czy pomyłki idą za podobieństwem fakeprintów (test permutacyjny)
    zeroshot    detektor i klastrowanie zero-shot NMF na fakeprintach [ZeroShot26]
    robustness  D0, D1_yt, D3_yt i NMF pod kodekami, zmianą głośności i edycjami prawdziwych nagrań
"""
import importlib
import sys

COMMANDS = {"logo": "logo", "zeroshot": "zeroshot", "robustness": "robustness"}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in ("-h", "--help") or argv[0] not in COMMANDS:
        print(__doc__)
        return 0 if argv and argv[0] in ("-h", "--help") else 2
    return importlib.import_module(f".{COMMANDS[argv[0]]}", __package__).main(argv[1:])


if __name__ == "__main__":
    sys.exit(main())

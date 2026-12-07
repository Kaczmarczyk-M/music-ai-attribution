"""Diagnostyka zapaści macierzy wyników B1 według ARIA26, arXiv 2605.16181, rozdz. 3.2.

S^seg to macierz M x T: wiersze to utwory train, kolumny to zapytania, czyli oceniane utwory.
scores.npy metod B1 ma kształt [30, 1000], wiersz to zapytanie. Tu S^seg = scores.npy^T, kształt
[1000, 30]. U nas utwór train jest jednym segmentem, więc S^seg = S^track. Nie normalizuję kolumn
i nie uśredniam, ARIA liczy wszystkie trzy diagnostyki na surowym S^seg. Obliczenia idą w float64.

- kappa, równanie 2: średnia |C_jj'| po parach j != j', gdzie C to macierz korelacji Pearsona między
  kolumnami S^seg. Odchylenie jest populacyjne. Kolumna o zerowej wariancji dostaje mianownik 1,
  tak jak w kodzie autorów, więc jej korelacje wychodzą 0. kappa bliskie 1 znaczy, że kolumny są
  prawie współliniowe z dokładnością do znaku i skali. kappa bierze |C|, więc kolumna przeciwna do
  reszty też daje 1. O rankingu niezależnym od zapytania mówi dopiero wspólny znak osi, v1_sign_share.
- r_i, równanie 3: sigma_i^2 / suma sigma_l^2 z SVD surowego S^seg, bez centrowania. Kwadraty wartości
  osobliwych, nie same wartości. Stała przesunięcia kolumny ląduje w pierwszej składowej, więc r1
  rośnie razem z p. ARIA nie pisze wprost o centrowaniu, wybieram wersję z kodu autorów, bez niego.
- r2_5: r2 + r3 + r4 + r5, bez r1. Tylko ta wersja zgadza się z tabelą 1 ARIA.
- p, równanie 4: średnia po kolumnach z M mu_j^2 / ||S_.j||^2, czyli udział energii kolumny niesiony
  przez jej średnią. To nie jest p-wartość testu.

ARIA nie podaje progu zapaści. Jedyna liczba to r1 >= 0.5 w legendzie rysunku 1, opisana jako
rank-1 dominant. Pole collapsed w wyniku to właśnie r1 >= 0.5. Tekst ARIA stosuje ten próg
niekonsekwentnie, więc collapsed to etykieta dominacji jednej składowej, a nie dowód zapaści.
Poza ARIA dodaję r1_centered: r1 po odjęciu średniej każdej kolumny. Ranking top-k nie zależy od
przesunięcia kolumny, więc r1_centered mówi, ile z r1 zostaje po usunięciu samego przesunięcia.
r_i zależy też od skali kolumn: jedna kolumna o dużym rozrzucie sama daje wysokie r1_centered.
Dlatego dodaję r1_standardized, r1 po standaryzacji każdej kolumny do średniej 0 i odchylenia 1,
oraz v1_sign_share: udział zapytań, w których pierwszy prawy wektor osobliwy macierzy wycentrowanej
ma znak większości. Wartość bliska 1 znaczy, że wszystkie zapytania przesuwa ta sama oś train.

Przed liczeniem sprawdzam orientację: kształt scores.npy musi być [liczba utworów z pieces.json,
liczba utworów train], a wyniki z top20.json każdej metody muszą się zgadzać z scores.npy w tych
samych komórkach.

Polecenie: uv run python -m partb collapse
Wynik: results/b1/collapse.json.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from partb import paths
from partb.analysis.b1_common import train_unit_ids
from partb.analysis.pieces import DEFAULT_OUT as DEFAULT_PIECES
from partb.analysis.pieces import PiecesSelection, load_verified_selection
from partb.analysis.queues import RESULTS_B1
from partb.fileio import file_sha256, read_json_object, write_json_atomic

logger = logging.getLogger(__name__)

METHODS = ("gradcos", "graddot", "clamp3", "ngram")
RANK1_THRESHOLD = 0.5
TOP_ENERGY = 5
DEFAULT_OUT = RESULTS_B1 / "collapse.json"
REFERENCE = "ARIA26, arXiv 2605.16181, rozdz. 3.2, równania 2-4"
ORIENTATION = "S^seg = scores.npy^T: wiersze to utwory train, kolumny to oceniane utwory"


@dataclass(frozen=True)
class CollapseDiagnostics:
    """Diagnostyki ARIA jednej macierzy S^seg [n_train, n_queries]."""

    n_train: int
    n_queries: int
    kappa: float
    r1: float
    r2_5: float
    p: float
    energy_top5: tuple[float, ...]
    r1_centered: float
    r1_standardized: float
    v1_sign_share: float

    @property
    def rank1_dominant(self) -> bool:
        """r1 >= 0.5, jedyny próg liczbowy w ARIA, z legendy rysunku 1."""
        return self.r1 >= RANK1_THRESHOLD

    def to_record(self) -> dict[str, Any]:
        """Pola do collapse.json."""
        return {
            "kappa": self.kappa,
            "r1": self.r1,
            "r2_5": self.r2_5,
            "p": self.p,
            "energy_top5": list(self.energy_top5),
            "r1_centered": self.r1_centered,
            "r1_standardized": self.r1_standardized,
            "v1_sign_share": self.v1_sign_share,
            "collapsed": self.rank1_dominant,
        }


def segment_matrix(scores: np.ndarray, *, n_queries: int, n_train: int) -> np.ndarray:
    """S^seg z scores.npy [zapytania, train]: transpozycja do [train, zapytania] w float64."""
    values = np.asarray(scores)
    if values.shape != (n_queries, n_train):
        raise ValueError(
            f"scores.npy ma kształt {values.shape}, oczekiwano [zapytania, train] = {(n_queries, n_train)}"
        )
    return values.T.astype(np.float64)


def _checked(seg: np.ndarray, n_train: int, n_queries: int) -> np.ndarray:
    values = np.asarray(seg, dtype=np.float64)
    if values.shape != (n_train, n_queries):
        raise ValueError(
            f"S^seg ma kształt {values.shape}, oczekiwano [train, zapytania] = {(n_train, n_queries)}"
        )
    if n_queries < 2 or n_train < 2:
        raise ValueError(f"potrzeba co najmniej 2 zapytań i 2 utworów train, jest {values.shape}")
    if not np.all(np.isfinite(values)):
        raise ValueError("S^seg zawiera NaN albo nieskończoność")
    if np.any(np.all(values == 0.0, axis=0)):
        raise ValueError("S^seg ma kolumnę zerową, p jest dla niej nieokreślone")
    return values


def energy_ratios(seg: np.ndarray) -> np.ndarray:
    """r_i = sigma_i^2 / suma sigma_l^2 z SVD surowej macierzy, malejąco."""
    squared = np.linalg.svd(np.asarray(seg, dtype=np.float64), compute_uv=False) ** 2
    total = squared.sum()
    return squared / total if total > 0 else np.zeros_like(squared)


def mean_abs_correlation(seg: np.ndarray) -> float:
    """kappa: średnia |Pearson| między kolumnami po parach bez przekątnej. Zerowa wariancja daje 0."""
    values = np.asarray(seg, dtype=np.float64)
    n_rows, n_cols = values.shape
    centered = values - values.mean(axis=0)
    spread = centered.std(axis=0)
    safe = np.where(spread > 0, spread, 1.0)
    corr = (centered.T @ centered) / (n_rows * np.outer(safe, safe))
    upper = np.triu_indices(n_cols, k=1)
    return float(np.abs(corr[upper]).mean())


def concentration_ratios(seg: np.ndarray) -> np.ndarray:
    """M mu_j^2 / ||S_.j||^2 dla każdej kolumny: udział energii kolumny niesiony przez średnią."""
    values = np.asarray(seg, dtype=np.float64)
    means = values.mean(axis=0)
    return values.shape[0] * means**2 / (values**2).sum(axis=0)


def standardized(seg: np.ndarray) -> np.ndarray:
    """Kolumny do średniej 0 i odchylenia populacyjnego 1. Kolumna stała zostaje zerowa."""
    values = np.asarray(seg, dtype=np.float64)
    centered = values - values.mean(axis=0)
    spread = centered.std(axis=0)
    return centered / np.where(spread > 0, spread, 1.0)


def first_axis_sign_share(seg: np.ndarray) -> float:
    """Udział kolumn ze znakiem większości w pierwszym prawym wektorze osobliwym wycentrowanej macierzy."""
    values = np.asarray(seg, dtype=np.float64)
    v1 = np.linalg.svd(values - values.mean(axis=0), full_matrices=False)[2][0]
    positive = int((v1 > 0).sum())
    negative = int((v1 < 0).sum())
    return max(positive, negative) / v1.size


def diagnose(seg: np.ndarray, *, n_train: int, n_queries: int) -> CollapseDiagnostics:
    """kappa, r1, r2:5 i p dla S^seg [n_train, n_queries]. Inny kształt, NaN albo kolumna zerowa to błąd."""
    values = _checked(seg, n_train, n_queries)
    ratios = energy_ratios(values)
    centered = energy_ratios(values - values.mean(axis=0))
    return CollapseDiagnostics(
        n_train=n_train,
        n_queries=n_queries,
        kappa=mean_abs_correlation(values),
        r1=float(ratios[0]),
        r2_5=float(ratios[1:TOP_ENERGY].sum()),
        p=float(concentration_ratios(values).mean()),
        energy_top5=tuple(float(r) for r in ratios[:TOP_ENERGY]),
        r1_centered=float(centered[0]),
        r1_standardized=float(energy_ratios(standardized(values))[0]),
        v1_sign_share=first_axis_sign_share(values),
    )


def check_top20(
    scores: np.ndarray, top: Mapping[str, Any], selection: PiecesSelection, rows: Mapping[str, int]
) -> None:
    """Wyniki z top20.json muszą leżeć w scores.npy w wierszu utworu i kolumnie unit_id."""
    order = [int(item["piece"]) for item in top["pieces"]]
    if top.get("pieces_sha256") != selection.file_sha256 or order != list(selection.indices):
        raise ValueError(f"{top.get('method')}: top20.json nie pasuje do pieces.json")
    for row, item in enumerate(top["pieces"]):
        cols = [rows[str(unit)] for unit in item["unit_ids"]]
        stored = np.asarray(scores[row, cols], dtype=np.float64)
        if not np.array_equal(stored, np.asarray(item["scores"], dtype=np.float64)):
            raise ValueError(
                f"{top.get('method')}: scores.npy nie zgadza się z top20.json dla utworu {order[row]}"
            )


def method_record(method_dir: Path, selection: PiecesSelection, rows: Mapping[str, int]) -> dict[str, Any]:
    """Diagnostyki jednej metody z jej scores.npy, po sprawdzeniu orientacji z top20.json."""
    path = Path(method_dir) / "scores.npy"
    scores = np.load(path, allow_pickle=False)
    seg = segment_matrix(scores, n_queries=len(selection.indices), n_train=len(rows))
    check_top20(scores, read_json_object(Path(method_dir) / "top20.json"), selection, rows)
    diag = diagnose(seg, n_train=len(rows), n_queries=len(selection.indices))
    return {
        "scores_sha256": file_sha256(path),
        "scores_shape": list(scores.shape),
        "seg_shape": list(seg.shape),
        **diag.to_record(),
    }


def build_parser() -> argparse.ArgumentParser:
    """Parser polecenia python -m partb.analysis.collapse."""
    parser = argparse.ArgumentParser(prog="python -m partb.analysis.collapse", description=__doc__)
    parser.add_argument("--generated", type=Path, default=paths.interim_dir() / "generated.npy")
    parser.add_argument("--pieces", type=Path, default=DEFAULT_PIECES)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_B1)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    return parser


def _run(args: argparse.Namespace) -> dict[str, Any]:
    selection = load_verified_selection(args.pieces, args.generated)
    unit_ids = train_unit_ids(paths.processed_dir())
    rows = {unit: row for row, unit in enumerate(unit_ids)}
    methods = {
        method: method_record(Path(args.results_dir) / method, selection, rows) for method in args.methods
    }
    return {
        "reference": REFERENCE,
        "orientation": ORIENTATION,
        "pieces_sha256": selection.file_sha256,
        "rank1_threshold": RANK1_THRESHOLD,
        "methods": methods,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Punkt wejścia CLI. Zwraca 0 po zapisaniu collapse.json, 1 przy błędzie."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    try:
        result = _run(args)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(args.out, result)
    except (ValueError, OSError, KeyError) as err:
        print(f"Błąd: {err}", file=sys.stderr)
        return 1
    for method, part in result["methods"].items():
        print(
            f"{method}: kappa {part['kappa']:.3f}, r1 {part['r1']:.3f}, r2:5 {part['r2_5']:.3f}, "
            f"p {part['p']:.4f}, r1 po centrowaniu {part['r1_centered']:.3f}, "
            f"r1 po standaryzacji {part['r1_standardized']:.3f}, znak v1 {part['v1_sign_share']:.2f}, "
            f"collapsed {part['collapsed']}"
        )
    print(f"Zapisano {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

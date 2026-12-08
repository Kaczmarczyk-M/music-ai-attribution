"""B1, metoda ngram: podobieństwo utworu do utworów train z n-gramów interwałów melodii.

Melodia i ciąg interwałów pochodzą z partb.analysis.intervals. Cechy to wszystkie n-gramy interwałów
dla n z {3, 4, 5, 6} w jednym worku, więc 3-gram i 6-gram są osobnymi cechami. Waga cechy to
liczba wystąpień razy IDF. IDF liczę na 1000 utworach train w wersji wygładzonej. Do N, liczby
utworów train, i do df, liczby utworów train z danym n-gramem, dodaję po jeden. IDF to logarytm
naturalny ich ilorazu plus jeden:

    idf = ln((1 + N) / (1 + df)) + 1

Wygładzenie daje skończoną wagę n-gramom, których nie ma w train. Taki n-gram zwiększa tylko normę
utworu, a ranking utworów train się od tego nie zmienia. Wynik to cosinus między wektorami.

Krótkie n-gramy od 3 interwałów łapią wspólne figury, długie do 6 dostają wyższe IDF, bo są rzadkie,
i ważą więcej przy dłuższych wspólnych fragmentach. Interwały zamiast wysokości nie zależą
od transpozycji. Ranking jest po wartościach float32 zapisanych w scores.npy. Remis wygrywa niższy
wiersz train.npy.

train.npy, units.csv i tokenizer.json muszą mieć sha256 z manifest.json danych. meta.json zapisuje
te hashe. Wybór utworów musi być w pieces.json, sprawdzony przez load_verified_selection wobec
--generated, domyślnie data/interim/generated.npy.
"""

from __future__ import annotations

import argparse
import logging
import math
import sys
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from partb import paths
from partb.analysis.b1_common import hub_summary, top_record, train_unit_ids, verified_files
from partb.analysis.intervals import as_int_lists, interval_sequences, load_split_intervals, load_tokenizer
from partb.analysis.pieces import DEFAULT_PIECES, RESULTS_B1, PiecesSelection, load_verified_selection
from partb.fileio import save_npy_atomic, write_json_atomic

logger = logging.getLogger(__name__)

METHOD = "ngram"
DEFAULT_NS = (3, 4, 5, 6)
DEFAULT_TOP_K = 20
DATA_FILES = ("train.npy", "units.csv", "tokenizer.json")
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def ngram_counts(sequence: Sequence[int], ns: Sequence[int]) -> Counter[tuple[int, ...]]:
    """Liczba wystąpień każdego n-gramu ciągu dla wszystkich n z ns."""
    if any(n < 1 for n in ns):
        raise ValueError(f"każde n musi być dodatnie, jest {list(ns)}")
    values = tuple(sequence)
    return Counter(values[i : i + n] for n in ns for i in range(len(values) - n + 1))


@dataclass(frozen=True)
class NgramIndex:
    """Odwrócony indeks TF-IDF utworów train w układzie CSR po identyfikatorze n-gramu.

    weights to tf * idf podzielone przez normę wektora utworu, więc iloczyn z wektorem zapytania
    o normie 1 daje cosinus.
    """

    ns: tuple[int, ...]
    n_units: int
    vocab: Mapping[tuple[int, ...], int]
    idf: np.ndarray
    indptr: np.ndarray
    rows: np.ndarray
    weights: np.ndarray

    def idf_of(self, gram: tuple[int, ...]) -> float:
        """IDF n-gramu. N-gram spoza train ma df równe 0."""
        gram_id = self.vocab.get(gram)
        if gram_id is None:
            return math.log(1 + self.n_units) + 1.0
        return float(self.idf[gram_id])


def _postings(
    sequences: Sequence[Sequence[int]], ns: Sequence[int]
) -> tuple[dict[tuple[int, ...], int], np.ndarray, np.ndarray, np.ndarray]:
    vocab: dict[tuple[int, ...], int] = {}
    gram_ids: list[int] = []
    rows: list[int] = []
    counts: list[int] = []
    for row, sequence in enumerate(sequences):
        for gram, count in ngram_counts(sequence, ns).items():
            gram_ids.append(vocab.setdefault(gram, len(vocab)))
            rows.append(row)
            counts.append(count)
    as_array = np.asarray
    return (
        vocab,
        as_array(gram_ids, dtype=np.int64),
        as_array(rows, dtype=np.int64),
        as_array(counts, np.float64),
    )


def build_index(sequences: Sequence[Sequence[int]], ns: Sequence[int] = DEFAULT_NS) -> NgramIndex:
    """Indeks TF-IDF ciągów interwałów train. IDF z wygładzeniem, wzór w docstringu modułu."""
    n_units = len(sequences)
    vocab, gram_ids, rows, counts = _postings(sequences, ns)
    df = np.bincount(gram_ids, minlength=len(vocab)).astype(np.float64)
    idf = np.log((1.0 + n_units) / (1.0 + df)) + 1.0
    weights = counts * idf[gram_ids]
    norms = np.sqrt(np.bincount(rows, weights=weights**2, minlength=n_units))
    weights = weights / norms[rows] if weights.size else weights
    order = np.argsort(gram_ids, kind="stable")
    indptr = np.concatenate(([0], np.cumsum(np.bincount(gram_ids, minlength=len(vocab)))))
    return NgramIndex(tuple(ns), n_units, vocab, idf, indptr, rows[order], weights[order])


def similarity(index: NgramIndex, query: Sequence[int]) -> np.ndarray:
    """Cosinus TF-IDF zapytania z każdym utworem train jako float64 [n_units]."""
    counts = ngram_counts(query, index.ns)
    scores = np.zeros(index.n_units, dtype=np.float64)
    if not counts:
        return scores
    query_weights = {gram: count * index.idf_of(gram) for gram, count in counts.items()}
    norm = math.sqrt(sum(weight**2 for weight in query_weights.values()))
    for gram, weight in query_weights.items():
        gram_id = index.vocab.get(gram)
        if gram_id is None:
            continue
        start, stop = index.indptr[gram_id], index.indptr[gram_id + 1]
        scores[index.rows[start:stop]] += (weight / norm) * index.weights[start:stop]
    return scores


def _selected_pieces(pieces_json: Path, generated: Path) -> tuple[PiecesSelection, np.ndarray]:
    """Wybór z pieces.json sprawdzony wobec generated i jego wiersze w kolejności oceny."""
    selection = load_verified_selection(pieces_json, generated)
    pieces = np.load(generated)
    if pieces.ndim != 2:
        raise ValueError(f"{generated}: oczekiwano tablicy [N, L], jest kształt {pieces.shape}")
    return selection, pieces[list(selection.indices)]


def run_ngram(
    pieces_json: Path, generated: Path, out_dir: Path, *, ns: tuple[int, ...], k: int
) -> dict[str, Any]:
    """Liczy scores.npy, top20.json i meta.json metody ngram w out_dir."""
    started = time.perf_counter()
    processed = paths.processed_dir()
    data_sha256 = verified_files(processed, DATA_FILES)
    selection, pieces = _selected_pieces(pieces_json, generated)
    tokenizer = load_tokenizer(processed / "tokenizer.json")
    train_ids = train_unit_ids(processed)
    index = build_index(as_int_lists(load_split_intervals(processed, "train", tokenizer)), ns)
    logger.info("indeks: %d n-gramów w %d utworach train", len(index.vocab), index.n_units)
    queries = as_int_lists(interval_sequences(tokenizer, pieces))
    scores = np.stack([similarity(index, query) for query in queries]).astype(np.float32)
    top = top_record(METHOD, scores, selection.indices, train_ids, selection.file_sha256, k=k)
    meta = {
        "method": METHOD,
        "ns": list(ns),
        "idf": "ln((1 + N) / (1 + df)) + 1, N utworów train",
        "data_sha256": data_sha256,
        "tf": "liczba wystąpień",
        "similarity": "cosinus",
        "top_k": k,
        "source": selection.source,
        "source_sha256": selection.source_sha256,
        "pieces_sha256": selection.file_sha256,
        "train_units": index.n_units,
        "vocab_size": len(index.vocab),
        "hubs": hub_summary(top),
        "run_seconds": round(time.perf_counter() - started, 2),
    }
    save_npy_atomic(out_dir / "scores.npy", scores)
    write_json_atomic(out_dir / "top20.json", top)
    write_json_atomic(out_dir / "meta.json", meta)
    return meta


def build_parser() -> argparse.ArgumentParser:
    """Parser argumentów komendy ngram."""
    parser = argparse.ArgumentParser(description="B1 ngram: TF-IDF n-gramów interwałów wobec utworów train")
    parser.add_argument("--pieces-json", type=Path, default=DEFAULT_PIECES)
    parser.add_argument("--generated", type=Path, default=None, help="domyślnie data/interim/generated.npy")
    parser.add_argument("--out-dir", type=Path, default=RESULTS_B1 / METHOD)
    parser.add_argument("--ns", type=int, nargs="+", default=list(DEFAULT_NS))
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Punkt wejścia metody ngram. Zwraca 0 po sukcesie i 1 po błędzie."""
    args = build_parser().parse_args(sys.argv[1:] if argv is None else list(argv))
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format=LOG_FORMAT)
    generated = args.generated or paths.interim_dir() / "generated.npy"
    try:
        meta = run_ngram(args.pieces_json, generated, args.out_dir, ns=tuple(args.ns), k=args.top_k)
    except (ValueError, OSError) as err:
        logger.debug("pełny ślad błędu", exc_info=True)
        print(f"Błąd: {err}", file=sys.stderr)
        return 1
    print(
        f"ngram: {meta['train_units']} utworów train, {meta['vocab_size']} n-gramów, {meta['run_seconds']} s"
    )
    print(f"zapisano {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

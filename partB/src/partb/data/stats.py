"""Statystyki korpusu: statusy plików, grupy, długości w tokenach, liczba grup na każde E.

Reprezentant grupy przy danym E to pierwszy plik w kolejności rosnącej relpath, który ma
co najmniej E tokenów. group_first to reprezentant przy E równym 1, group_max to najdłuższy plik grupy.
Grupa kwalifikuje się przy danym E, gdy ma reprezentanta.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from partb.data.dedup import STATUS_OK, Grouping
from partb.data.lakh import ScanResult
from partb.data.settings import DataSettings, settings_hash
from partb.data.tokenize import TokenCount

STATS_E = (1024, 2048, 4096, 8192)
QUANTILES = (
    ("min", 0.0),
    ("p01", 0.01),
    ("p05", 0.05),
    ("p10", 0.1),
    ("p25", 0.25),
    ("p50", 0.5),
    ("p75", 0.75),
    ("p90", 0.9),
    ("p95", 0.95),
    ("p99", 0.99),
    ("max", 1.0),
)
EXAMPLES_PER_STATUS = 3
MAX_SKIPPED_EXAMPLES = 10
LABEL_WIDTH = 19


def quantiles(values: Sequence[int]) -> dict[str, Any]:
    """Kwantyle metodą lower, więc każda wartość to długość, która naprawdę wystąpiła."""
    if not values:
        return {"n": 0}
    array = np.asarray(values, dtype=np.int64)
    result: dict[str, Any] = {"n": int(array.size)}
    result.update((name, int(np.quantile(array, q, method="lower"))) for name, q in QUANTILES)
    result["mean"] = round(float(array.mean()), 1)
    return result


def ok_count(count: TokenCount) -> int | None:
    """Liczba tokenów pliku, który się stokenizował, inaczej None."""
    return count.n_tokens_full if count.status == STATUS_OK else None


def group_lengths(scan: ScanResult, tokens: Mapping[str, TokenCount], grouping: Grouping) -> list[list[int]]:
    """Długości plików każdej grupy w kolejności relpath, bez plików bez tokenów."""
    by_relpath = {f.relpath: ok_count(tokens[f.sha256]) for f in scan.files}
    return [
        [n for n in (by_relpath[relpath] for relpath in group.members) if n is not None]
        for group in grouping.groups
    ]


def representative_lengths(lengths: Sequence[Sequence[int]], min_tokens: int) -> list[int]:
    """Długość reprezentanta każdej grupy, która ma plik z co najmniej min_tokens."""
    return [
        next(n for n in group if n >= min_tokens) for group in lengths if any(n >= min_tokens for n in group)
    ]


def corpus_counts(scan: ScanResult, tokens: Mapping[str, TokenCount], grouping: Grouping) -> dict[str, Any]:
    """Liczby plików według statusu i liczby grup po kolejnych łączeniach."""
    statuses = Counter(tokens[f.sha256].status for f in scan.files)
    return {
        "files_scanned": len(scan.files),
        "files_skipped": len(scan.skipped),
        "files_unique_sha256": len({f.sha256 for f in scan.files}),
        "files_by_status": dict(sorted(statuses.items())),
        "groups_artist_title": grouping.n_name_groups,
        "groups_after_content": grouping.n_after_content,
        "groups_final": len(grouping.groups),
        "groups_merged": len(grouping.merged),
    }


def failure_examples(scan: ScanResult, tokens: Mapping[str, TokenCount]) -> list[dict[str, Any]]:
    """Do EXAMPLES_PER_STATUS przykładów każdego statusu innego niż ok, z treścią błędu."""
    seen: Counter[str] = Counter()
    examples = []
    for file in scan.files:
        count = tokens[file.sha256]
        if count.status != STATUS_OK and seen[count.status] < EXAMPLES_PER_STATUS:
            seen[count.status] += 1
            examples.append({"relpath": file.relpath, "status": count.status, "error": count.error})
    return examples


def compute_stats(
    cfg: DataSettings, scan: ScanResult, tokens: Mapping[str, TokenCount], grouping: Grouping
) -> dict[str, Any]:
    """Statystyki korpusu do stats.json: liczności, kwantyle długości i grupy na każde E."""
    lengths = group_lengths(scan, tokens, grouping)
    e_values = sorted({*STATS_E, cfg.units.tokens_per_unit})
    file_lengths = [n for n in (ok_count(tokens[f.sha256]) for f in scan.files) if n is not None]
    return {
        "settings_hash": settings_hash(cfg),
        "tokens_per_unit": cfg.units.tokens_per_unit,
        "groups_needed": cfg.split.n_train + cfg.split.n_val + cfg.split.n_heldout,
        "counts": corpus_counts(scan, tokens, grouping),
        "tokens": {
            "files": quantiles(file_lengths),
            "group_first": quantiles([group[0] for group in lengths if group]),
            "group_max": quantiles([max(group) for group in lengths if group]),
            "representative_by_E": {str(e): quantiles(representative_lengths(lengths, e)) for e in e_values},
        },
        "eligible_by_E": {str(e): sum(1 for group in lengths if group and max(group) >= e) for e in e_values},
        "failure_examples": failure_examples(scan, tokens),
        "skipped_examples": [
            {"relpath": skipped.relpath, "reason": skipped.reason}
            for skipped in scan.skipped[:MAX_SKIPPED_EXAMPLES]
        ],
    }


def _quantile_row(label: str, values: Mapping[str, Any]) -> str:
    cells = [f"{values.get(name, '-'):>7}" for name, _ in QUANTILES]
    return f"{label:<{LABEL_WIDTH}}{values['n']:>7}" + "".join(cells)


def format_table(result: Mapping[str, Any]) -> str:
    """Tekst do wypisania w terminalu."""
    counts = result["counts"]
    tokens = result["tokens"]
    lines = [
        f"pliki: {counts['files_scanned']}, pominięte przy skanowaniu: {counts['files_skipped']}",
        "statusy: " + ", ".join(f"{name} {n}" for name, n in counts["files_by_status"].items()),
        f"grupy artysta/tytuł: {counts['groups_artist_title']}, po łączeniu treści: "
        f"{counts['groups_after_content']}, ostatecznie: {counts['groups_final']}",
        "",
        f"{'długość w tokenach':<{LABEL_WIDTH}}{'n':>7}" + "".join(f"{name:>7}" for name, _ in QUANTILES),
        _quantile_row("pliki", tokens["files"]),
        _quantile_row("grupa, pierwszy", tokens["group_first"]),
        _quantile_row("grupa, najdłuższy", tokens["group_max"]),
        "",
        f"{'E':>6}  grupy z reprezentantem  mediana długości reprezentanta",
    ]
    for e, n in result["eligible_by_E"].items():
        median = tokens["representative_by_E"][e].get("p50", "-")
        lines.append(f"{e:>6}  {n:>22}  {median:>31}")
    lines.append(f"potrzeba grup do podziału: {result['groups_needed']} przy E={result['tokens_per_unit']}")
    return "\n".join(lines)

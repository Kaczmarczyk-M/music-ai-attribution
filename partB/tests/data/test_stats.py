"""Testy statystyk długości tokenów i tabeli dla stats."""

from __future__ import annotations

from partb.data import stats
from partb.data.dedup import Group, Grouping
from partb.data.lakh import MidiFile, ScanResult, SkippedFile
from partb.data.settings import settings_from_dict
from partb.data.tokenize import TokenCount
from tests.data.helpers import small_settings_dict


def _corpus() -> tuple[ScanResult, dict[str, TokenCount], Grouping]:
    lengths = {"A/a.mid": 40, "A/a.1.mid": 10, "B/b.mid": 2000, "C/c.mid": None, "D/d.mid": 5000}
    files = tuple(
        MidiFile(rel.split("/")[0], "t", rel, f"{i:064x}", 1, rel.split("/")[0].lower())
        for i, rel in enumerate(sorted(lengths))
    )
    tokens = {
        f.sha256: TokenCount(f.sha256, "ok", n, None)
        if (n := lengths[f.relpath]) is not None
        else TokenCount(f.sha256, "load_error", 0, "ValueError: zły plik")
        for f in files
    }
    groups = tuple(
        Group(f"g{i:05d}", i, (key,), tuple(f.relpath for f in files if f.group_key == key))
        for i, key in enumerate(("a", "b", "c", "d"))
    )
    scan = ScanResult(files, (SkippedFile("x.txt", "plik poza katalogiem artysty"),))
    return scan, tokens, Grouping(groups, n_name_groups=4, n_after_content=4, merged=())


def test_quantiles_use_observed_values() -> None:
    result = stats.quantiles([5, 1, 3, 2, 4])
    assert (result["n"], result["min"], result["p50"], result["max"]) == (5, 1, 3, 5)
    assert stats.quantiles([]) == {"n": 0}


def test_compute_stats_counts_and_eligibility() -> None:
    cfg = settings_from_dict(small_settings_dict())
    scan, tokens, grouping = _corpus()
    result = stats.compute_stats(cfg, scan, tokens, grouping)
    assert result["eligible_by_E"] == {"32": 3, "1024": 2, "2048": 1, "4096": 1, "8192": 0}
    assert result["tokens"]["group_first"]["n"] == 3
    assert result["tokens"]["group_first"]["min"] == 10
    assert result["tokens"]["representative_by_E"]["32"]["min"] == 40
    assert result["counts"]["files_by_status"] == {"load_error": 1, "ok": 4}
    assert result["counts"]["files_skipped"] == 1
    assert result["failure_examples"] == [
        {"relpath": "C/c.mid", "status": "load_error", "error": "ValueError: zły plik"}
    ]
    assert result["groups_needed"] == 5


def test_format_table_mentions_every_e() -> None:
    cfg = settings_from_dict(small_settings_dict())
    scan, tokens, grouping = _corpus()
    table = stats.format_table(stats.compute_stats(cfg, scan, tokens, grouping))
    for value in ("32", "1024", "2048", "4096", "8192", "load_error"):
        assert value in table

"""Testy przebiegu prepare i stats na małym korpusie w układzie clean_midi."""

from __future__ import annotations

import csv
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from symusic import Score

from partb.data import jobs, pipeline, split
from partb.data.dedup import Group, Grouping
from partb.data.fsio import file_sha256, read_json
from partb.data.lakh import MidiFile
from partb.data.settings import DataSettings, settings_from_dict, settings_hash, settings_to_dict
from partb.data.tokenize import TokenCount, build_tokenizer, token_ids
from tests.data.conftest import DataEnv, install_lakh_archive
from tests.data.helpers import (
    TrackSpec,
    lakh_corpus,
    make_midi,
    make_tar_gz,
    melody,
    small_settings_dict,
    song,
)

CORPUS = lakh_corpus()


@pytest.fixture(scope="module")
def cfg() -> DataSettings:
    return settings_from_dict(small_settings_dict())


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_prepare_writes_contract_files(lakh_env: DataEnv, cfg: DataSettings) -> None:
    manifest = pipeline.run_prepare(cfg, workers=1)
    out = lakh_env.processed_dir
    assert manifest["units"] == {"train": 3, "val": 1, "heldout": 1, "tokens_per_unit": 32}
    counts = manifest["counts"]
    assert (counts["files_scanned"], counts["files_skipped"]) == (13, 2)
    assert (counts["groups_artist_title"], counts["groups_after_content"], counts["groups_final"]) == (
        11,
        10,
        10,
    )
    assert counts["groups_eligible"] == 7
    assert manifest["config"] == settings_to_dict(cfg)
    assert manifest["settings_hash"] == settings_hash(cfg)
    assert manifest["source"]["asset"] == "lakh_clean_midi"
    assert set(manifest["versions"]) >= {"python", "numpy", "miditok", "symusic"}
    for name, entry in manifest["files"].items():
        assert file_sha256(out / name) == entry["sha256"]


def test_prepared_tokens_are_file_prefixes(lakh_env: DataEnv, cfg: DataSettings) -> None:
    pipeline.run_prepare(cfg, workers=1)
    out = lakh_env.processed_dir
    tokenizer = build_tokenizer(cfg.tokenizer)
    units = _rows(out / "units.csv")
    assert len({unit["group_id"] for unit in units}) == len(units) == 5
    for name in ("train", "val", "heldout"):
        array = np.load(out / f"{name}.npy", allow_pickle=False)
        for unit in (u for u in units if u["split"] == name):
            full = token_ids(tokenizer, Score.from_midi(CORPUS[unit["source_relpath"]]))
            assert np.array_equal(array[int(unit["row"])], full[:32])
            assert int(unit["n_tokens_full"]) == full.size


def test_sources_csv_lists_every_file_with_status(lakh_env: DataEnv, cfg: DataSettings) -> None:
    pipeline.run_prepare(cfg, workers=1)
    rows = {row["relpath"]: row for row in _rows(lakh_env.processed_dir / pipeline.SOURCES_NAME)}
    assert set(rows) == set(CORPUS)
    assert rows["Artist B/Broken.mid"]["status"] == "load_error"
    assert rows["Artist B/Broken.mid"]["error"]
    assert rows["Artist B/Short.mid"]["status"] == "too_few_notes"
    assert rows["Queen/temp2.wav"]["status"] == "skipped"
    assert rows["Copycat/Song One Cover.mid"]["group_id"] == rows["Artist A/Song One.mid"]["group_id"]


def test_prepare_refuses_to_overwrite_without_force(lakh_env: DataEnv, cfg: DataSettings) -> None:
    first = pipeline.run_prepare(cfg, workers=1)
    with pytest.raises(FileExistsError, match="--force"):
        pipeline.run_prepare(cfg, workers=1)
    second = pipeline.run_prepare(cfg, workers=1, force=True)
    assert second["files"] == first["files"]


def test_prepare_resumes_from_cache(
    lakh_env: DataEnv, cfg: DataSettings, monkeypatch: pytest.MonkeyPatch
) -> None:
    pipeline.run_stats(cfg, workers=1)

    def boom(*_args: Any) -> None:
        raise AssertionError("wynik powinien pochodzić z pamięci podręcznej")

    monkeypatch.setattr(jobs, "analyze_bytes", boom)
    monkeypatch.setattr(jobs, "count_tokens_bytes", boom)
    manifest = pipeline.run_prepare(cfg, workers=1)
    assert manifest["units"]["train"] == 3


def test_truncated_cache_recomputes_only_the_lost_record(
    lakh_env: DataEnv, cfg: DataSettings, monkeypatch: pytest.MonkeyPatch
) -> None:
    pipeline.run_stats(cfg, workers=1)
    (content_cache,) = (lakh_env.interim_dir / "cache").glob("content-*.jsonl")
    content_cache.write_bytes(content_cache.read_bytes()[:-20])
    calls = []
    original = jobs.analyze_bytes

    def counting(data: bytes, sha256: str, settings: DataSettings) -> Any:
        calls.append(sha256)
        return original(data, sha256, settings)

    monkeypatch.setattr(jobs, "analyze_bytes", counting)
    pipeline.run_stats(cfg, workers=1)
    assert len(calls) == 1


def test_pool_gives_the_same_files(lakh_env: DataEnv, cfg: DataSettings) -> None:
    pooled = pipeline.run_prepare(cfg, workers=2)
    shutil.rmtree(lakh_env.interim_dir / "cache")
    single = pipeline.run_prepare(cfg, workers=1, force=True)
    assert pooled["files"] == single["files"]


def test_missing_archive_names_the_download_command(data_env: DataEnv, cfg: DataSettings) -> None:
    with pytest.raises(FileNotFoundError, match="download --only lakh_clean_midi"):
        pipeline.run_stats(cfg, workers=1)


def test_wrong_archive_is_rejected(data_env: DataEnv, cfg: DataSettings) -> None:
    archive = data_env.raw_dir / "lakh" / "clean_midi.tar.gz"
    archive.parent.mkdir(parents=True)
    make_tar_gz(archive, CORPUS)
    with pytest.raises(ValueError, match="rozmiar|sha256"):
        pipeline.run_stats(cfg, workers=1)


def test_missing_archive_root_is_an_error(lakh_env: DataEnv) -> None:
    other = settings_from_dict(small_settings_dict(source={"archive_root": "inne"}))
    with pytest.raises(ValueError, match="brak katalogu inne"):
        pipeline.run_stats(other, workers=1)


def test_too_few_groups_for_the_split(lakh_env: DataEnv) -> None:
    big = settings_from_dict(small_settings_dict(split={"n_train": 10}))
    with pytest.raises(ValueError, match="za mało"):
        pipeline.run_prepare(big, workers=1)
    assert not (lakh_env.processed_dir / "manifest.json").exists()


def test_representatives_follow_the_documented_rule() -> None:
    files = [
        MidiFile("A", "x", "A/x.1.mid", "1" * 64, 10, "a/x"),
        MidiFile("A", "x", "A/x.mid", "2" * 64, 10, "a/x"),
        MidiFile("B", "y", "B/y.mid", "3" * 64, 10, "b/y"),
    ]
    grouping = Grouping(
        groups=(
            Group("g00000", 0, ("a/x",), ("A/x.1.mid", "A/x.mid")),
            Group("g00001", 1, ("b/y",), ("B/y.mid",)),
        ),
        n_name_groups=2,
        n_after_content=2,
        merged=(),
    )
    tokens = {
        "1" * 64: TokenCount("1" * 64, "ok", 10, None),
        "2" * 64: TokenCount("2" * 64, "ok", 100, None),
        "3" * 64: TokenCount("3" * 64, "load_error", 0, "błąd"),
    }
    assert [c.relpath for c in pipeline.representatives(grouping, files, tokens, 5)] == ["A/x.1.mid"]
    assert [c.relpath for c in pipeline.representatives(grouping, files, tokens, 50)] == ["A/x.mid"]
    assert pipeline.representatives(grouping, files, tokens, 101) == ()


def test_stats_json_and_eligible_counts(lakh_env: DataEnv, cfg: DataSettings) -> None:
    result = pipeline.run_stats(cfg, workers=1)
    assert read_json(lakh_env.processed_dir / pipeline.STATS_NAME) == result
    assert result["eligible_by_E"]["32"] == 7
    assert set(result["eligible_by_E"]) == {"32", "1024", "2048", "4096", "8192"}
    assert result["counts"]["groups_artist_title"] == 11
    assert result["counts"]["files_by_status"]["load_error"] == 1
    assert not (lakh_env.processed_dir / "manifest.json").exists()


def test_artist_aliases_share_a_group(
    data_env: DataEnv, monkeypatch: pytest.MonkeyPatch, cfg: DataSettings
) -> None:
    install_lakh_archive(data_env, monkeypatch, {**CORPUS, "D Artist/Song Seven.mid": song(10)})
    counts = pipeline.run_prepare(cfg, workers=1)["counts"]
    assert (counts["groups_artist_title"], counts["groups_after_content"], counts["groups_final"]) == (
        12,
        11,
        10,
    )
    rows = {row["relpath"]: row for row in _rows(data_env.processed_dir / pipeline.SOURCES_NAME)}
    assert rows["D Artist/Song Seven.mid"]["group_id"] == rows["Artist D/Song Seven.mid"]["group_id"]


def _near_copy(seed: int, shift: int) -> bytes:
    """Ta sama melodia co song(seed), ostatnia nuta wyżej o shift. Hash treści jest inny."""
    notes = melody(seed).notes
    last = notes[-1]
    return make_midi(TrackSpec(notes=(*notes[:-1], (last[0], last[1], last[2] + shift))))


NEAR_COPIES = {
    "Y Artist/Song Three Live.mid": _near_copy(3, 1),
    "Z Artist/Song Three Edit.mid": _near_copy(3, 2),
}
TRIPLE = {"Artist B/Song Three.mid", *NEAR_COPIES}


def test_near_duplicates_are_dropped_and_reported(data_env: DataEnv, monkeypatch: pytest.MonkeyPatch) -> None:
    install_lakh_archive(data_env, monkeypatch, {**CORPUS, **NEAR_COPIES})
    # 9 kandydatów, z czego 7 różnych, a podział potrzebuje 7. Przejście kończy się więc
    # na ostatnim kandydacie spoza trójki. Przy ziarnie 7 cała trójka leży przed nim w permutacji.
    every = settings_from_dict(small_settings_dict(split={"n_train": 4, "n_val": 2, "n_heldout": 1}))
    manifest = pipeline.run_prepare(every, workers=1)
    corpus = pipeline.build_corpus(every, 1)
    candidates = pipeline.representatives(corpus.grouping, corpus.tree.scan.files, corpus.tokens, 32)
    order = [c.relpath for c in split.shuffled_candidates(candidates, every.split)]
    positions = [i for i, relpath in enumerate(order) if relpath in TRIPLE]
    assert len(order) == 9
    assert max(positions) < max(i for i, relpath in enumerate(order) if relpath not in TRIPLE)
    assert manifest["counts"]["groups_eligible"] == 9
    assert manifest["counts"]["near_duplicates_dropped"] == 2
    assert "near_duplicates" in manifest["rules"]
    used = {row["source_relpath"] for row in _rows(data_env.processed_dir / "units.csv")}
    assert len(used) == 7
    (kept,) = used & TRIPLE
    reports = _rows(data_env.processed_dir / "near_duplicates.csv")
    assert {row["dropped_relpath"] for row in reports} == TRIPLE - {kept}
    assert {row["kept_relpath"] for row in reports} == {kept}
    assert {float(row["shared_fraction"]) for row in reports} == {1.0}
    assert manifest["files"]["near_duplicates.csv"]["sha256"]


def test_too_few_groups_after_dropping_near_duplicates(
    data_env: DataEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_lakh_archive(data_env, monkeypatch, {**CORPUS, **NEAR_COPIES})
    every = settings_from_dict(small_settings_dict(split={"n_train": 5, "n_val": 2, "n_heldout": 1}))
    with pytest.raises(ValueError, match="bliskich duplikatów"):
        pipeline.run_prepare(every, workers=1)
    assert not (data_env.processed_dir / "manifest.json").exists()


def test_without_near_duplicates_the_split_is_the_plain_permutation(
    lakh_env: DataEnv, cfg: DataSettings
) -> None:
    pipeline.run_prepare(cfg, workers=1)
    corpus = pipeline.build_corpus(cfg, 1)
    candidates = pipeline.representatives(
        corpus.grouping, corpus.tree.scan.files, corpus.tokens, cfg.units.tokens_per_unit
    )
    expected = split.units_csv_text(split.assign_splits(candidates, cfg.split))
    assert (lakh_env.processed_dir / "units.csv").read_text(encoding="utf-8") == expected
    assert _rows(lakh_env.processed_dir / "near_duplicates.csv") == []

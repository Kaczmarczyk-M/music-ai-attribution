"""Przebieg danych: archiwum, skan, analiza treści, tokeny, grupy, podział, zapis.

prepare i stats mają wspólne etapy aż do grup. Wyniki na plik trafiają do interim/cache
jako JSONL. Nazwa pliku zawiera hash ustawień, od których wynik zależy, i wersje bibliotek,
więc zmiana konfiguracji zaczyna nowy plik. Przerwany przebieg wznawia się od ostatniego wyniku.
prepare nie nadpisuje gotowego processed/ bez force.
"""

from __future__ import annotations

import csv
import io
import logging
import os
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any

from partb import paths
from partb.data.cache import append_records, read_records
from partb.data.dedup import HASH_VERSION, ContentInfo, Grouping, group_files
from partb.data.download import verify_file
from partb.data.jobs import KIND_CONTENT, KIND_COUNT, Job, progress, run_jobs
from partb.data.lakh import MidiFile, ScanResult, read_marker, safe_extract, scan, verify_against_marker
from partb.data.near_dup import HASH_VERSION as NGRAM_HASH_VERSION
from partb.data.registry import get_asset
from partb.data.selection import (
    NEAR_DUPLICATES_NAME,
    near_duplicates_csv_text,
    select_units,
    token_arrays,
)
from partb.data.settings import DataSettings, section_hash, settings_hash, settings_to_dict
from partb.data.split import (
    MANIFEST_NAME,
    Candidate,
    ProcessedOutput,
    write_processed,
)
from partb.data.stats import compute_stats, corpus_counts, ok_count
from partb.data.tokenize import (
    REPRESENTATION_VERSION,
    TokenCount,
    build_tokenizer,
    pick_representative,
    token_filter_status,
    tokenizer_json_text,
    vocab_info,
)
from partb.fileio import write_json_atomic
from partb.provenance import git_state, library_versions, utc_now

logger = logging.getLogger(__name__)

STATS_NAME = "stats.json"
SOURCES_NAME = "sources.csv"
SOURCES_COLUMNS = (
    "relpath",
    "artist",
    "title",
    "sha256",
    "size_bytes",
    "group_id",
    "status",
    "n_notes",
    "end_quarters",
    "n_tokens_full",
    "error",
)
STATUS_SKIPPED = "skipped"
MAX_WORKERS = 8
GROUPING_RULE = (
    "klucz artysta/tytuł po NFC i casefold bez końcówki .N; union-find łączy klucze o wspólnym hashu treści, "
    "a przy dedup.merge_artist_aliases także klucze o tych samych słowach artysty bez the i tych samych "
    "słowach tytułu"
)
REPRESENTATIVE_RULE = (
    "pierwszy plik grupy w kolejności rosnącej relpath, który się wczytał, przeszedł progi [filter], "
    "dał się stokenizować i ma co najmniej E tokenów"
)
SPLIT_RULE = (
    "grupy z reprezentantem po numerze grupy, kolejność numpy.random.default_rng(split.seed).permutation, "
    "z pominięciem bliskich duplikatów utworów już wybranych, potem kolejno n_train do train, "
    "n_val do val, n_heldout do heldout"
)
NEAR_DUPLICATE_RULE = (
    "zbiory n-gramów długości dedup.near_duplicate_ngram z pierwszych E tokenów; para jest bliskim "
    "duplikatem, gdy liczba wspólnych n-gramów podzielona przez rozmiar mniejszego zbioru wynosi "
    "co najmniej dedup.near_duplicate_threshold; zostaje utwór wcześniejszy w permutacji podziału"
)


@dataclass(frozen=True)
class SourceTree:
    archive: Path
    root: Path
    scan: ScanResult


@dataclass(frozen=True, eq=False)
class Corpus:
    tree: SourceTree
    content: Mapping[str, ContentInfo]
    tokens: Mapping[str, TokenCount]
    grouping: Grouping


def default_workers() -> int:
    """Domyślna liczba procesów: min(MAX_WORKERS, liczba CPU)."""
    return max(1, min(MAX_WORKERS, os.cpu_count() or 1))


def cache_dir() -> Path:
    """Katalog pamięci podręcznej wyników na plik w interim/."""
    return paths.interim_dir() / "cache"


def prepare_source(cfg: DataSettings) -> SourceTree:
    """Sprawdza archiwum w raw/, rozpakowuje je raz do interim/ i skanuje pliki."""
    asset = get_asset(cfg.source.asset)
    archive = paths.raw_dir() / asset.dest
    if not archive.exists():
        raise FileNotFoundError(
            f"brak {archive}. Najpierw: uv run python -m partb download --only {asset.name}"
        )
    problem = verify_file(archive, asset)
    if problem is not None:
        raise ValueError(f"{archive}: {problem}. Plik w raw/ nie zgadza się z rejestrem")
    dest = safe_extract(
        archive, paths.interim_dir() / f"{asset.name}-{asset.sha256[:12]}", archive_sha256=asset.sha256
    )
    root = dest / cfg.source.archive_root
    if not root.is_dir():
        raise ValueError(f"brak katalogu {cfg.source.archive_root} w archiwum {archive.name}")
    marker = read_marker(dest)
    if marker is None:
        raise ValueError(f"{dest}: brak znacznika rozpakowania")
    result = scan(root, cfg.source.extensions)
    verify_against_marker(result, marker, cfg.source.archive_root)
    logger.info("skan %s: %d plików, %d pominiętych", root, len(result.files), len(result.skipped))
    return SourceTree(archive, root, result)


def _unique_jobs(files: Sequence[MidiFile]) -> list[Job]:
    """Jedno zadanie na sha256, z pierwszym relpath w kolejności rosnącej."""
    first: dict[str, str] = {}
    for file in sorted(files, key=lambda f: f.relpath):
        first.setdefault(file.sha256, file.relpath)
    return [Job(relpath, sha256) for sha256, relpath in sorted(first.items())]


def _cached_records(
    path: Path, todo: Sequence[Job], kind: str, cfg: DataSettings, tree: SourceTree, workers: int
) -> dict[str, dict[str, Any]]:
    cached = read_records(path)
    pending = [job for job in todo if job.sha256 not in cached]
    logger.info(
        "%s: %d wyników z %s, %d do policzenia", kind, len(todo) - len(pending), path.name, len(pending)
    )
    fresh: dict[str, dict[str, Any]] = {}

    def produce() -> Iterator[dict[str, Any]]:
        results = run_jobs(kind, pending, settings=cfg, root=tree.root, workers=workers)
        for record in progress(results, len(pending), kind):
            fresh[record["sha256"]] = record
            yield record

    append_records(path, produce())
    merged = {**cached, **fresh}
    return {job.sha256: merged[job.sha256] for job in todo}


def content_stage(cfg: DataSettings, tree: SourceTree, workers: int) -> dict[str, ContentInfo]:
    """Analiza treści każdego unikalnego pliku, z pamięci podręcznej albo liczona."""
    extra = {"hash": HASH_VERSION, "symusic": metadata.version("symusic")}
    key = section_hash(cfg, "filter", "dedup", extra=extra)[:16]
    path = cache_dir() / f"content-{key}.jsonl"
    records = _cached_records(path, _unique_jobs(tree.scan.files), KIND_CONTENT, cfg, tree, workers)
    return {sha256: ContentInfo.from_dict(record) for sha256, record in records.items()}


def token_stage(
    cfg: DataSettings, tree: SourceTree, content: Mapping[str, ContentInfo], workers: int
) -> dict[str, TokenCount]:
    """Liczba tokenów każdego pliku, który przeszedł progi. Pozostałe dostają status powodu."""
    statuses = {sha256: token_filter_status(info, cfg.filter) for sha256, info in content.items()}
    skipped = {
        sha256: TokenCount(sha256, status, 0, content[sha256].error)
        for sha256, status in statuses.items()
        if status is not None
    }
    todo = [job for job in _unique_jobs(tree.scan.files) if job.sha256 not in skipped]
    extra = {
        "representation": REPRESENTATION_VERSION,
        "miditok": metadata.version("miditok"),
        "symusic": metadata.version("symusic"),
    }
    path = cache_dir() / f"tokens-{section_hash(cfg, 'tokenizer', extra=extra)[:16]}.jsonl"
    records = _cached_records(path, todo, KIND_COUNT, cfg, tree, workers)
    return {**skipped, **{sha256: TokenCount.from_dict(record) for sha256, record in records.items()}}


def build_corpus(cfg: DataSettings, workers: int) -> Corpus:
    """Wspólne etapy prepare i stats: archiwum, skan, treść, tokeny i grupy."""
    build_tokenizer(cfg.tokenizer)
    tree = prepare_source(cfg)
    content = content_stage(cfg, tree, workers)
    tokens = token_stage(cfg, tree, content, workers)
    grouping = group_files(tree.scan.files, content, merge_aliases=cfg.dedup.merge_artist_aliases)
    logger.info(
        "grupy artysta/tytuł: %d, po łączeniu treści: %d, ostatecznie: %d",
        grouping.n_name_groups,
        grouping.n_after_content,
        len(grouping.groups),
    )
    return Corpus(tree, content, tokens, grouping)


def representatives(
    grouping: Grouping, files: Sequence[MidiFile], tokens: Mapping[str, TokenCount], min_tokens: int
) -> tuple[Candidate, ...]:
    """Grupy z reprezentantem według REPRESENTATIVE_RULE."""
    by_relpath = {file.relpath: file for file in files}
    candidates = []
    for group in grouping.groups:
        counts = {relpath: ok_count(tokens[by_relpath[relpath].sha256]) for relpath in group.members}
        chosen = pick_representative(group.members, counts, min_tokens)
        if chosen is None:
            continue
        file = by_relpath[chosen]
        count = counts[chosen]
        if count is None:
            raise RuntimeError(f"{chosen}: reprezentant bez liczby tokenów")
        candidates.append(
            Candidate(group.group_id, group.index, file.artist, file.title, file.relpath, file.sha256, count)
        )
    return tuple(candidates)


def sources_csv_text(corpus: Corpus) -> str:
    """Każdy plik z archiwum: grupa, status, liczby i treść błędu."""
    group_of = {relpath: group.group_id for group in corpus.grouping.groups for relpath in group.members}
    rows = []
    for file in corpus.tree.scan.files:
        info, count = corpus.content[file.sha256], corpus.tokens[file.sha256]
        rows.append(
            [file.relpath, file.artist, file.title, file.sha256, file.size_bytes, group_of[file.relpath]]
            + [
                count.status,
                info.n_notes,
                round(info.end_quarters, 3),
                count.n_tokens_full,
                count.error or "",
            ]
        )
    rows.extend(
        [s.relpath, "", "", "", "", "", STATUS_SKIPPED, "", "", "", s.reason]
        for s in corpus.tree.scan.skipped
    )
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(SOURCES_COLUMNS)
    writer.writerows(sorted(rows, key=lambda row: row[0]))
    return buffer.getvalue()


def manifest_metadata(
    cfg: DataSettings, corpus: Corpus, candidates: Sequence[Candidate], n_near_duplicates: int
) -> dict[str, Any]:
    """Metadane manifest.json poza listą plików, licznościami podziałów i słownikiem."""
    asset = get_asset(cfg.source.asset)
    source = {
        "asset": asset.name,
        "url": asset.url,
        "sha256": asset.sha256,
        "size_bytes": asset.size_bytes,
        "license": asset.license,
        "license_url": asset.license_url,
    }
    commit, dirty = git_state(paths.PARTB_ROOT)
    return {
        "created_utc": utc_now(),
        "settings_hash": settings_hash(cfg),
        "config": settings_to_dict(cfg),
        "source": source,
        "counts": {
            **corpus_counts(corpus.tree.scan, corpus.tokens, corpus.grouping),
            "groups_eligible": len(candidates),
            "near_duplicates_dropped": n_near_duplicates,
        },
        "git": {"commit": commit, "dirty": dirty},
        "versions": library_versions(),
        "rules": {
            "grouping": GROUPING_RULE,
            "representative": REPRESENTATIVE_RULE,
            "split": SPLIT_RULE,
            "near_duplicates": NEAR_DUPLICATE_RULE,
            "ngram_hash": NGRAM_HASH_VERSION,
            "content_hash": HASH_VERSION,
            "representation": REPRESENTATION_VERSION,
        },
    }


def run_prepare(cfg: DataSettings, *, workers: int, force: bool = False) -> dict[str, Any]:
    """Cały przebieg prepare. Zwraca zapisany manifest."""
    out = paths.processed_dir()
    if (out / MANIFEST_NAME).exists() and not force:
        raise FileExistsError(
            f"{out / MANIFEST_NAME} już istnieje, a gotowych danych się nie nadpisuje. "
            "Nowy zbiór: inny PARTB_DATA_DIR albo prepare --force"
        )
    corpus = build_corpus(cfg, workers)
    candidates = representatives(
        corpus.grouping, corpus.tree.scan.files, corpus.tokens, cfg.units.tokens_per_unit
    )
    selection = select_units(cfg, corpus.tree.root, candidates, workers)
    tokenizer = build_tokenizer(cfg.tokenizer)
    output = ProcessedOutput(
        units=selection.units,
        tokens=token_arrays(selection.units, selection.heads),
        vocab=vocab_info(tokenizer),
        tokenizer_json=tokenizer_json_text(tokenizer),
        extra_files={
            SOURCES_NAME: sources_csv_text(corpus),
            NEAR_DUPLICATES_NAME: near_duplicates_csv_text(selection.near_duplicates),
        },
    )
    metadata = manifest_metadata(cfg, corpus, candidates, len(selection.near_duplicates))
    return write_processed(out, output, metadata)


def run_stats(cfg: DataSettings, *, workers: int) -> dict[str, Any]:
    """Statystyki korpusu zapisane do processed/stats.json."""
    corpus = build_corpus(cfg, workers)
    result = {
        "created_utc": utc_now(),
        **compute_stats(cfg, corpus.tree.scan, corpus.tokens, corpus.grouping),
    }
    write_json_atomic(paths.processed_dir() / STATS_NAME, result)
    return result

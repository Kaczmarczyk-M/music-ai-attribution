"""Testy zadań na plikach: w procesie głównym i w puli procesów spawn."""

from __future__ import annotations

import logging
from operator import itemgetter
from pathlib import Path

import numpy as np
import pytest

from partb.data import jobs
from partb.data.dedup import STATUS_LOAD_ERROR, STATUS_OK, analyze_bytes
from partb.data.fsio import sha256_bytes
from partb.data.settings import DataSettings, settings_from_dict
from tests.data.helpers import small_settings_dict, song


@pytest.fixture(scope="module")
def cfg() -> DataSettings:
    return settings_from_dict(small_settings_dict())


@pytest.fixture
def tree(tmp_path: Path) -> tuple[Path, list[jobs.Job]]:
    files = {"A/one.mid": song(1), "A/two.mid": song(2), "B/broken.mid": b"zepsute"}
    for relpath, payload in files.items():
        (tmp_path / relpath).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / relpath).write_bytes(payload)
    return tmp_path, [jobs.Job(relpath, sha256_bytes(payload)) for relpath, payload in sorted(files.items())]


def test_content_jobs_in_process(cfg: DataSettings, tree: tuple[Path, list[jobs.Job]]) -> None:
    root, todo = tree
    results = list(jobs.run_jobs(jobs.KIND_CONTENT, todo, settings=cfg, root=root, workers=1))
    expected = [analyze_bytes((root / j.relpath).read_bytes(), j.sha256, cfg).to_dict() for j in todo]
    assert results == expected
    assert [r["status"] for r in results] == [STATUS_OK, STATUS_OK, STATUS_LOAD_ERROR]


def test_changed_file_stops_the_run(cfg: DataSettings, tree: tuple[Path, list[jobs.Job]]) -> None:
    root, todo = tree
    wrong = [jobs.Job(todo[0].relpath, "0" * 64)]
    with pytest.raises(ValueError, match="zmienił się"):
        list(jobs.run_jobs(jobs.KIND_CONTENT, wrong, settings=cfg, root=root, workers=1))


def test_empty_job_list_starts_nothing(cfg: DataSettings, tmp_path: Path) -> None:
    assert list(jobs.run_jobs(jobs.KIND_COUNT, [], settings=cfg, root=tmp_path, workers=4)) == []


def test_unknown_kind_is_an_error(cfg: DataSettings, tree: tuple[Path, list[jobs.Job]]) -> None:
    root, todo = tree
    with pytest.raises(ValueError, match="nieznany rodzaj"):
        list(jobs.run_jobs("inne", todo, settings=cfg, root=root, workers=1))


def test_head_job_returns_uint16_prefix(cfg: DataSettings, tree: tuple[Path, list[jobs.Job]]) -> None:
    root, todo = tree
    counted = list(jobs.run_jobs(jobs.KIND_COUNT, todo[:1], settings=cfg, root=root, workers=1))
    head_job = jobs.Job(todo[0].relpath, todo[0].sha256, n_tokens=16)
    (result,) = jobs.run_jobs(jobs.KIND_HEAD, [head_job], settings=cfg, root=root, workers=1)
    assert result.sha256 == todo[0].sha256
    assert result.tokens.dtype == np.uint16 and result.tokens.shape == (16,)
    assert result.n_tokens_full == counted[0]["n_tokens_full"]


def test_pool_matches_in_process(cfg: DataSettings, tree: tuple[Path, list[jobs.Job]]) -> None:
    root, todo = tree
    for kind in (jobs.KIND_CONTENT, jobs.KIND_COUNT):
        single = list(jobs.run_jobs(kind, todo, settings=cfg, root=root, workers=1))
        pooled = list(jobs.run_jobs(kind, todo, settings=cfg, root=root, workers=2))
        by_sha = itemgetter("sha256")
        assert sorted(pooled, key=by_sha) == sorted(single, key=by_sha)


def test_progress_logs_and_passes_items(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO, logger="partb.data.jobs"):
        assert list(jobs.progress(iter([1, 2, 3]), 3, "próba")) == [1, 2, 3]
    assert "próba: 3/3" in caplog.text

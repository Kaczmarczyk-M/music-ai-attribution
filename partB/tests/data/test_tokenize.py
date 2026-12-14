"""Testy tokenizacji REMI: import bez torch, zgodność konfiguracji, scalanie ścieżek, reprezentant."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from symusic import Score

from partb.data import tokenize
from partb.data.dedup import STATUS_LOAD_ERROR, STATUS_OK, STATUS_TOO_FEW_NOTES, ContentInfo
from partb.data.settings import DataSettings, settings_from_dict
from tests.data.helpers import TrackSpec, drums, make_midi, melody, repo_settings_dict, small_settings_dict

NO_TORCH_SCRIPT = """
import importlib.util, sys
from partb.data import cli, dedup, download, lakh, pipeline, split, stats, tokenize
tokenize.load_miditok()
tokenize.build_tokenizer(__import__("partb.data.settings", fromlist=["x"]).load_settings().tokenizer)
print("torch" in sys.modules, importlib.util.find_spec("miditok") is not None)
"""


@pytest.fixture(scope="module")
def cfg() -> DataSettings:
    return settings_from_dict(small_settings_dict())


@pytest.fixture(scope="module")
def tokenizer(cfg: DataSettings) -> object:
    return tokenize.build_tokenizer(cfg.tokenizer)


def test_data_package_runs_without_torch() -> None:
    completed = subprocess.run(
        [sys.executable, "-c", NO_TORCH_SCRIPT], capture_output=True, text=True, check=True, timeout=120
    )
    assert completed.stdout.split() == ["False", "True"]


def test_repo_tokenizer_vocab(tokenizer: object) -> None:
    vocab = tokenize.vocab_info(tokenizer)
    assert (vocab["pad_id"], vocab["bos_id"], vocab["eos_id"]) == (0, 1, 2)
    assert 100 < vocab["vocab_size"] < 65536
    names = set(tokenizer.vocab)  # type: ignore[attr-defined]
    assert "MASK_None" not in names
    assert not any(name.startswith(("TimeSig_", "Program_", "Tempo_")) for name in names)


def test_effective_config_mismatch_is_an_error() -> None:
    raw = repo_settings_dict()
    raw["tokenizer"]["config"]["use_rests"] = True
    raw["tokenizer"]["config"]["use_note_duration_programs"] = [0]
    changed = settings_from_dict(raw)
    with pytest.warns(UserWarning), pytest.raises(ValueError, match="use_rests"):
        tokenize.build_tokenizer(changed.tokenizer)


def test_field_mismatch_message() -> None:
    assert tokenize.field_mismatch({"a", "b"}, {"a", "b"}) is None
    assert "nowe" in (tokenize.field_mismatch({"a", "b", "c"}, {"a", "b"}) or "")
    assert "z" in (tokenize.field_mismatch({"a"}, {"a", "z"}) or "")


def test_merged_score_drops_drums_and_merges_tracks() -> None:
    first = TrackSpec(((0.0, 1.0, 60), (1.0, 1.0, 62)), program=0)
    second = TrackSpec(((0.5, 1.0, 40),), program=33)
    score = Score.from_midi(make_midi(first, second, drums(4), tpq=96))
    merged = tokenize.merged_score(score)
    assert merged.ticks_per_quarter == 96
    assert len(merged.tracks) == 1
    track = merged.tracks[0]
    assert (track.program, track.is_drum) == (0, False)
    assert track.notes.numpy()["pitch"].tolist() == [60, 40, 62]


def test_token_ids_are_one_stream_without_specials(tokenizer: object) -> None:
    first = melody(1, 20)
    second = TrackSpec(tuple((on, dur, pitch - 12) for on, dur, pitch in melody(2, 20).notes), program=40)
    two_tracks = tokenize.token_ids(tokenizer, Score.from_midi(make_midi(first, second, drums())))
    one_track = tokenize.token_ids(
        tokenizer, Score.from_midi(make_midi(TrackSpec(first.notes + second.notes)))
    )
    assert np.array_equal(two_tracks, one_track)
    assert two_tracks[0] == tokenizer["Bar_None"]  # type: ignore[index]
    assert not {0, 1, 2} & set(two_tracks.tolist())


def test_doubled_notes_are_removed(tokenizer: object) -> None:
    single = tokenize.token_ids(tokenizer, Score.from_midi(make_midi(melody(3, 20))))
    doubled = tokenize.token_ids(tokenizer, Score.from_midi(make_midi(melody(3, 20), melody(3, 20))))
    assert np.array_equal(single, doubled)


def test_count_tokens_statuses(tokenizer: object) -> None:
    data = make_midi(melody(4, 30))
    ok = tokenize.count_tokens_bytes(data, "a" * 64, tokenizer)
    assert (ok.status, ok.error) == (STATUS_OK, None)
    assert ok.n_tokens_full == len(tokenize.token_ids(tokenizer, Score.from_midi(data)))
    broken = tokenize.count_tokens_bytes(b"zepsute", "b" * 64, tokenizer)
    assert broken.status == STATUS_LOAD_ERROR and broken.n_tokens_full == 0
    assert tokenize.TokenCount.from_dict(ok.to_dict()) == ok


def test_count_tokens_file(tmp_path: Path, tokenizer: object) -> None:
    path = tmp_path / "x.mid"
    path.write_bytes(make_midi(melody(4, 30)))
    assert tokenize.count_tokens_file(path, "a" * 64, tokenizer).n_tokens_full > 0


def test_first_tokens(tokenizer: object) -> None:
    data = make_midi(melody(5, 30))
    full = tokenize.token_ids(tokenizer, Score.from_midi(data))
    head, n_full = tokenize.first_tokens_bytes(data, tokenizer, 16)
    assert head.dtype == np.uint16 and head.shape == (16,)
    assert np.array_equal(head, full[:16]) and n_full == len(full)
    with pytest.raises(ValueError, match="tokenów"):
        tokenize.first_tokens_bytes(data, tokenizer, len(full) + 1)


@pytest.mark.parametrize(
    ("status", "n_notes", "end", "expected"),
    [
        (STATUS_OK, 100, 10.0, None),
        (STATUS_LOAD_ERROR, 0, 0.0, STATUS_LOAD_ERROR),
        (STATUS_TOO_FEW_NOTES, 3, 1.0, STATUS_TOO_FEW_NOTES),
        (STATUS_OK, 10**6, 10.0, tokenize.STATUS_TOO_MANY_NOTES),
        (STATUS_OK, 100, 10.0**6, tokenize.STATUS_TOO_LONG),
    ],
)
def test_token_filter_status(
    cfg: DataSettings, status: str, n_notes: int, end: float, expected: str | None
) -> None:
    info = ContentInfo("0" * 64, status, n_notes, end, "h" if status == STATUS_OK else None, None)
    assert tokenize.token_filter_status(info, cfg.filter) == expected


def test_pick_representative() -> None:
    members = ("A/b.mid", "A/a.mid", "A/c.mid")
    counts = {"A/a.mid": 10, "A/b.mid": None, "A/c.mid": 50}
    assert tokenize.pick_representative(members, counts, 5) == "A/a.mid"
    assert tokenize.pick_representative(members, counts, 20) == "A/c.mid"
    assert tokenize.pick_representative(members, counts, 51) is None


def test_tokenizer_json_loads_back(tmp_path: Path, tokenizer: object) -> None:
    text = tokenize.tokenizer_json_text(tokenizer)
    path = tmp_path / "tokenizer.json"
    path.write_text(text, encoding="utf-8")
    loaded = tokenize.load_miditok().REMI(params=path)
    assert loaded.vocab == tokenizer.vocab  # type: ignore[attr-defined]
    assert json.loads(text)["config"]["use_time_signatures"] is False
    assert tokenize.tokenizer_json_text(tokenizer) == text

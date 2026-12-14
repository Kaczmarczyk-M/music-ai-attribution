"""Układ katalogu benchmarku budowany z plików data/raw/dattri_benchmark bez sieci."""

from __future__ import annotations

import json
import pickle
import zipfile
from pathlib import Path

import pretty_midi
import pytest
import torch

from b0 import layout


def _write_midi(path: Path) -> None:
    midi = pretty_midi.PrettyMIDI()
    piano = pretty_midi.Instrument(program=0)
    for i in range(40):
        piano.notes.append(
            pretty_midi.Note(velocity=80, pitch=60 + i % 12, start=i * 0.25, end=i * 0.25 + 0.2)
        )
    midi.instruments.append(piano)
    midi.write(str(path))


def _make_raw(raw: Path) -> None:
    raw.mkdir()
    (raw / "lds").mkdir()
    torch.save(torch.zeros(3, 2), raw / "lds" / "target_values_lds.pt")
    torch.save(torch.zeros(3, 4, dtype=torch.long), raw / "lds" / "indices_lds.pt")
    with zipfile.ZipFile(raw / "maestro_musictransformer_full.zip", "w") as zf:
        zf.writestr("0/model_weights_0.pt", b"weights0")
        zf.writestr("0/indices.txt", "0\n1\n")
        zf.writestr("1/model_weights_0.pt", b"weights1")
    with zipfile.ZipFile(raw / "generated_music.zip", "w") as zf:
        zf.writestr("rand_0.mid.pickle", pickle.dumps(list(range(300))))
    midi_path = raw / "a.midi"
    _write_midi(midi_path)
    meta = [
        {"midi_filename": "2018/a.midi", "split": "train"},
        {"midi_filename": "2018/a.midi", "split": "test"},
    ]
    with zipfile.ZipFile(raw / "maestro-v2.0.0-midi.zip", "w") as zf:
        zf.writestr("maestro-v2.0.0/maestro-v2.0.0.json", json.dumps(meta))
        zf.write(midi_path, "maestro-v2.0.0/2018/a.midi")


def test_check_member_rejects_unsafe_names() -> None:
    for name in ("../x", "/etc/passwd", "a/../../b"):
        with pytest.raises(ValueError, match="niebezpieczna"):
            layout.check_member(name)
    layout.check_member("0/model_weights_0.pt")


def test_prepare_builds_layout_expected_by_load_benchmark(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    _make_raw(raw)
    bench = tmp_path / "bench"
    info = layout.prepare(raw, bench)
    paths = layout.BenchPaths(bench)
    assert (paths.models_full / "0" / "model_weights_0.pt").read_bytes() == b"weights0"
    assert not (paths.models_full / "1").exists()
    assert paths.models_half.is_dir() and not any(paths.models_half.iterdir())
    assert (paths.lds / "indices_lds.pt").is_file()
    assert (paths.generated / "rand_0.mid.pickle").is_file()
    assert (paths.dataset / "generated_music.zip").is_file()
    assert len(list((paths.processed / "train").iterdir())) == 1
    assert set(info["sha256"]) == set(layout.RAW_FILES)
    layout.check_ready(bench)


def test_prepare_twice_is_noop(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    _make_raw(raw)
    bench = tmp_path / "bench"
    first = layout.prepare(raw, bench)
    second = layout.prepare(raw, bench)
    assert first["sha256"] == second["sha256"]


def test_check_ready_fails_on_missing_layout(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="prepare"):
        layout.check_ready(tmp_path / "missing")


def test_prepare_fails_without_raw_file(tmp_path: Path) -> None:
    (tmp_path / "raw").mkdir()
    with pytest.raises(FileNotFoundError, match="maestro"):
        layout.prepare(tmp_path / "raw", tmp_path / "bench")

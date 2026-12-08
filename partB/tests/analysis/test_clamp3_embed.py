"""Metoda B1 clamp3 po stronie partB z udawanym narzędziem CLaMP 3.

Udawane narzędzie to skrypt Pythona z tym samym CLI co tools/clamp3: setup i embed. Embedding pliku
MIDI to unormowany histogram wysokości nut, więc początek utworu jest najbliżej swojego utworu.
"""

from __future__ import annotations

import json
import shlex
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from symusic import Score

from partb.analysis import b1_common
from partb.analysis import clamp3_embed as ce
from partb.analysis import clamp3_io as cio
from partb.fileio import file_sha256
from tests.analysis.conftest import SymbolicData, write_pieces_json

FAKE_TOOL = """
import argparse, json, sys
from pathlib import Path
import numpy as np
from symusic import Score

parser = argparse.ArgumentParser()
parser.add_argument("--third-party")
sub = parser.add_subparsers(dest="command", required=True)
setup = sub.add_parser("setup"); setup.add_argument("--archive", required=True)
emb = sub.add_parser("embed")
for name in ("--list", "--output", "--weights", "--text-model", "--device"):
    emb.add_argument(name, required=True)
args = parser.parse_args()
log = Path(__file__).with_suffix(".calls")
with log.open("a") as handle:
    handle.write(json.dumps(sys.argv[1:]) + "\\n")
if args.command == "setup":
    sys.exit(0)
if FAIL:
    print("model się nie wczytał", file=sys.stderr)
    sys.exit(1)
paths = [Path(line) for line in Path(args.list).read_text().splitlines() if line]
vectors = []
for path in paths:
    score = Score(str(path))
    hist = np.zeros(128)
    for track in score.tracks:
        for note in track.notes:
            hist[note.pitch] += 1
    vectors.append(hist + 1e-3)
np.save(args.output, np.asarray(vectors, dtype=np.float32))
Path(args.output).with_suffix(".json").write_text(json.dumps({"dim": 128, "clamp3_commit": "fake"}))
"""


def make_fake_tool(directory: Path, *, fail: bool = False) -> tuple[str, Path]:
    """Skrypt udawanego narzędzia. Zwraca polecenie dla --tool-cmd i plik z listą wywołań."""
    script = directory / "fake_clamp3_tool.py"
    script.write_text(f"FAIL = {fail}\n" + FAKE_TOOL, encoding="utf-8")
    return shlex.join([sys.executable, str(script)]), script.with_suffix(".calls")


def make_raw(data_dir: Path) -> Path:
    """Pliki CLaMP 3 w raw o nazwach jak na serwerze. Treść nie ma znaczenia dla udawanego narzędzia."""
    raw = data_dir / "raw" / "clamp3"
    (raw / "weights").mkdir(parents=True)
    (raw / "xlm-roberta-base").mkdir()
    (raw / "clamp3-9016d2b0c8d12d1aa79c2e0ab201e6822bdc83a8.tar.gz").write_bytes(b"x")
    (raw / "weights" / "weights_clamp3_c2_h_size_768.pth").write_bytes(b"w")
    return raw


def write_pieces(path: Path, generated: Path, n_select: int) -> tuple[Path, tuple[int, ...]]:
    return path, write_pieces_json(path, generated, n_select, seed=1)


def run_main(data: SymbolicData, tmp_path: Path, *extra: str, fail: bool = False) -> tuple[int, Path, Path]:
    tool, calls = make_fake_tool(tmp_path, fail=fail)
    make_raw(data.data_dir)
    out = tmp_path / "results" / "clamp3"
    args = ["--out-dir", str(out), "--work-dir", str(tmp_path / "work"), "--tool-cmd", tool]
    args += ["--top-k", "3", "--sanity-crops", "4", "--pieces", str(tmp_path / "results" / "pieces.json")]
    return ce.main([*args, *extra]), out, calls


def test_cosine_scores_matches_definition() -> None:
    pieces = np.array([[1.0, 0.0], [1.0, 1.0]], dtype=np.float32)
    train = np.array([[2.0, 0.0], [0.0, 3.0], [1.0, 1.0]], dtype=np.float32)
    scores = cio.cosine_scores(pieces, train)
    assert scores.dtype == np.float32
    expected = np.array([[1.0, 0.0, 2**-0.5], [2**-0.5, 2**-0.5, 1.0]], dtype=np.float32)
    np.testing.assert_allclose(scores, expected, atol=1e-6)


def test_cosine_scores_rejects_zero_vector() -> None:
    with pytest.raises(ValueError, match="zerow"):
        cio.cosine_scores(np.zeros((1, 2), np.float32), np.ones((2, 2), np.float32))


def test_tokens_to_midi_keeps_notes(symbolic_data: SymbolicData, tmp_path: Path) -> None:
    tokenizer = ce.load_tokenizer(symbolic_data.data_dir / "processed" / "tokenizer.json")
    path = tmp_path / "unit.mid"
    cio.tokens_to_midi(tokenizer, symbolic_data.train[0], path, tpq=480)
    score = Score(str(path))
    expected = tokenizer.decode([symbolic_data.train[0].astype(int).tolist()])
    assert score.ticks_per_quarter == 480
    assert [n.pitch for n in score.tracks[0].notes] == [n.pitch for n in expected.tracks[0].notes]
    assert len(score.tracks[0].notes) > 10


def test_tool_env_drops_partb_virtualenv(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VIRTUAL_ENV", "/x/partB/.venv")
    monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", "/x/env")
    env = cio.tool_env()
    assert "VIRTUAL_ENV" not in env and "UV_PROJECT_ENVIRONMENT" not in env
    assert "PATH" in env


def test_main_writes_shared_format(symbolic_data: SymbolicData, tmp_path: Path) -> None:
    generated = symbolic_data.data_dir / "interim" / "generated.npy"
    pieces, indices = write_pieces(tmp_path / "results" / "pieces.json", generated, 3)
    code, out, calls = run_main(symbolic_data, tmp_path)
    assert code == 0
    scores = np.load(out / "scores.npy")
    assert scores.dtype == np.float32 and scores.shape == (3, 6)
    top = json.loads((out / "top20.json").read_text(encoding="utf-8"))
    assert top["method"] == "clamp3" and top["pieces_sha256"] == file_sha256(pieces)
    assert [item["piece"] for item in top["pieces"]] == list(indices)
    position = indices.index(1)
    copy = top["pieces"][position]
    assert copy["unit_ids"][0] == symbolic_data.train_unit_ids[4]
    assert copy["scores"] == sorted(copy["scores"], reverse=True)
    assert copy["scores"][0] == pytest.approx(float(scores[position].max()))
    assert all(isinstance(unit, str) for item in top["pieces"] for unit in item["unit_ids"])
    commands = [json.loads(line)[0] for line in calls.read_text().splitlines()]
    assert commands == ["setup", "embed"]


def test_main_reports_sanity_hubs_and_meta(symbolic_data: SymbolicData, tmp_path: Path) -> None:
    generated = symbolic_data.data_dir / "interim" / "generated.npy"
    _, indices = write_pieces(tmp_path / "results" / "pieces.json", generated, 3)
    code, out, _ = run_main(symbolic_data, tmp_path)
    assert code == 0
    meta: dict[str, Any] = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert meta["embedding_dim"] == 128
    assert meta["n_train"] == 6 and meta["pieces"] == list(indices)
    sanity = meta["sanity"]
    assert sanity["crop_rows"] == [0, 1, 3, 5]
    assert sanity["self_top1"] == 4
    assert sanity["mean_self_cosine"] > sanity["mean_other_cosine"]
    processed = symbolic_data.data_dir / "processed"
    assert meta["train_sha256"] == file_sha256(processed / "train.npy")
    assert meta["tokenizer_sha256"] == file_sha256(processed / "tokenizer.json")
    top = json.loads((out / "top20.json").read_text(encoding="utf-8"))
    assert meta["hubs"] == b1_common.hub_summary(top)


def test_main_window_diagnostic(symbolic_data: SymbolicData, tmp_path: Path) -> None:
    generated = symbolic_data.data_dir / "interim" / "generated.npy"
    _, indices = write_pieces(tmp_path / "results" / "pieces.json", generated, 3)
    code, out, _ = run_main(symbolic_data, tmp_path)
    assert code == 0
    windows = json.loads((out / "run.json").read_text(encoding="utf-8"))["windows"]
    assert windows["window_tokens"] == 96 and windows["windows_per_unit"] == 2
    assert len(windows["top_k_overlap_with_full"]) == 3
    matrix = np.load(tmp_path / "work" / "scores_windows.npy")
    assert matrix.shape == (3, 6)
    assert matrix[indices.index(1), 4] == pytest.approx(1.0, abs=1e-6)


def test_main_without_windows(symbolic_data: SymbolicData, tmp_path: Path) -> None:
    generated = symbolic_data.data_dir / "interim" / "generated.npy"
    write_pieces(tmp_path / "results" / "pieces.json", generated, 3)
    code, out, _ = run_main(symbolic_data, tmp_path, "--no-windows")
    assert code == 0
    assert json.loads((out / "run.json").read_text(encoding="utf-8"))["windows"] == {}
    assert not (tmp_path / "work" / "midi" / "windows").exists()


def test_window_scores_take_best_window() -> None:
    pieces = np.array([[1.0, 0.0]])
    windows = np.array([[0.0, 1.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    np.testing.assert_allclose(ce.window_scores(pieces, windows, 2), [[1.0, 2**-0.5]], atol=1e-6)
    with pytest.raises(ValueError, match="okien"):
        ce.window_scores(pieces, windows[:3], 2)


def test_main_requires_pieces_json(symbolic_data: SymbolicData, tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="make pieces"):
        run_main(symbolic_data, tmp_path)
    assert not (tmp_path / "results" / "clamp3" / "scores.npy").exists()


def test_main_rejects_data_changed_after_manifest(symbolic_data: SymbolicData, tmp_path: Path) -> None:
    generated = symbolic_data.data_dir / "interim" / "generated.npy"
    write_pieces(tmp_path / "results" / "pieces.json", generated, 3)
    train = symbolic_data.data_dir / "processed" / "train.npy"
    np.save(train, symbolic_data.train[::-1])
    with pytest.raises(ValueError, match="manifestu danych"):
        run_main(symbolic_data, tmp_path)
    assert not (tmp_path / "results" / "clamp3" / "scores.npy").exists()


def test_main_rejects_pieces_of_other_file(symbolic_data: SymbolicData, tmp_path: Path) -> None:
    other = tmp_path / "other.npy"
    np.save(other, symbolic_data.generated[:1])
    write_pieces(tmp_path / "results" / "pieces.json", other, 1)
    with pytest.raises(ValueError, match="source_sha256"):
        run_main(symbolic_data, tmp_path)
    assert not (tmp_path / "results" / "clamp3" / "scores.npy").exists()


def test_main_fails_when_tool_fails(symbolic_data: SymbolicData, tmp_path: Path) -> None:
    generated = symbolic_data.data_dir / "interim" / "generated.npy"
    write_pieces(tmp_path / "results" / "pieces.json", generated, 2)
    with pytest.raises(RuntimeError, match="model się nie wczytał"):
        run_main(symbolic_data, tmp_path, fail=True)
    assert not (tmp_path / "results" / "clamp3" / "top20.json").exists()


def test_run_tool_timeout_is_runtime_error(tmp_path: Path) -> None:
    script = tmp_path / "slow.py"
    script.write_text("import sys, time\nprint('zaczynam', file=sys.stderr, flush=True)\ntime.sleep(5)\n")
    with pytest.raises(RuntimeError, match="nie skończyło w 0.5 s"):
        cio.run_tool([sys.executable, str(script)], [], timeout=0.5)


def test_main_requires_single_weights_file(symbolic_data: SymbolicData, tmp_path: Path) -> None:
    raw = make_raw(symbolic_data.data_dir)
    (raw / "weights" / "weights_clamp3_c2_other.pth").write_bytes(b"w")
    with pytest.raises(FileNotFoundError, match="dokładnie jednego"):
        cio.find_raw_files(raw)

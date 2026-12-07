"""Cecha globalna: segmenty po PATCH_LENGTH łatek i średnia ważona ich długością.

Test z prawdziwymi wagami działa tylko, gdy CLAMP3_RAW_DIR wskazuje katalog data/raw/clamp3
i kod jest rozpakowany w third_party.
"""

from __future__ import annotations

import io
import os
from pathlib import Path
from types import SimpleNamespace

import mido
import numpy as np
import pytest
import torch

from clamp3_tool import embed, source


class FakePatchilizer:
    """encode zwraca n łatek, gdzie n to liczba linii tekstu. Łatka i ma wszędzie wartość i."""

    pad_token_id = 0

    def encode(self, text: str, add_special_patches: bool = False) -> list[list[int]]:
        assert add_special_patches
        return [[i + 1] * 4 for i in range(len(text.splitlines()))]


class FakeModel:
    """Cecha segmentu to średnia wartości łatek pod maską, w jednym wymiarze."""

    def __init__(self) -> None:
        self.calls: list[int] = []

    def get_symbolic_features(
        self, symbolic_inputs: torch.Tensor, symbolic_masks: torch.Tensor, get_global: bool
    ) -> torch.Tensor:
        assert get_global and symbolic_inputs.shape == (1, 3, 4)
        mask = symbolic_masks[0]
        self.calls.append(int(mask.sum()))
        values = symbolic_inputs[0, :, 0].float()
        return ((values * mask).sum() / mask.sum()).view(1, 1)


def fake_official() -> SimpleNamespace:
    return SimpleNamespace(config=SimpleNamespace(PATCH_LENGTH=3, PATCH_SIZE=4))


def test_global_feature_weights_segments_like_official_code() -> None:
    model = FakeModel()
    text = "\n".join(["x"] * 7)
    feature = embed.global_feature(fake_official(), model, FakePatchilizer(), text, "cpu")
    # Łatki 1..7, segmenty [1,2,3], [4,5,6] i ostatnie trzy [5,6,7] z wagą 1.
    assert model.calls == [3, 3, 3]
    expected = (2.0 * 3 + 5.0 * 3 + 6.0 * 1) / 7
    np.testing.assert_allclose(feature, [expected], rtol=1e-6)


def test_global_feature_short_input_uses_mask() -> None:
    model = FakeModel()
    feature = embed.global_feature(fake_official(), model, FakePatchilizer(), "a\nb", "cpu")
    assert model.calls == [2]
    np.testing.assert_allclose(feature, [1.5], rtol=1e-6)


@pytest.mark.weights
@pytest.mark.skipif("CLAMP3_RAW_DIR" not in os.environ, reason="brak CLAMP3_RAW_DIR z wagami CLaMP 3")
def test_real_weights_give_768_dim_deterministic_features(tmp_path: Path) -> None:
    raw = Path(os.environ["CLAMP3_RAW_DIR"])
    embed.set_offline()
    official = source.load_official(source.find_source())
    midi = tmp_path / "a.mid"
    midi.write_bytes(_tiny_midi())
    weights = next((raw / "weights").glob("weights_clamp3_c2_*.pth"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    result = embed.embed_files(official, [midi, midi], weights, raw / "xlm-roberta-base", device)
    assert result.vectors.shape == (2, 768)
    assert np.all(np.isfinite(result.vectors))
    np.testing.assert_array_equal(result.vectors[0], result.vectors[1])


def _tiny_midi() -> bytes:
    """Cztery nuty w jednej ścieżce, 480 ticków na ćwierćnutę."""
    track = mido.MidiTrack()
    for pitch in (60, 64, 67, 72):
        track.append(mido.Message("note_on", note=pitch, velocity=80, time=0))
        track.append(mido.Message("note_off", note=pitch, velocity=0, time=240))
    midi = mido.MidiFile(ticks_per_beat=480)
    midi.tracks.append(track)
    buffer = io.BytesIO()
    midi.save(file=buffer)
    return buffer.getvalue()

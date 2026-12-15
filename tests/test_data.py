"""Reguła czystego zbioru (load_meta) i ochrona przed profilami atrybucji z innej tabeli klipów."""
import numpy as np
import pytest

from x5.a1 import profiles
from x5.data import CLASSES, GENS, load_meta


@pytest.fixture
def dirty_root(tmp_path):
    for c in CLASSES:
        (tmp_path / c).mkdir()
        for name in ("a", "b", "take 2"):                  # „take 2” nie jest kopią, bo nie ma „take”
            (tmp_path / c / f"{name}.wav").touch()
    (tmp_path / "real" / "a 2.wav").touch()                # kopia macOS
    for g in GENS:
        (tmp_path / g / "unpaired.wav").touch()            # fake bez klipu real
    return tmp_path


def test_load_meta_drops_copies_and_unpaired_fakes(dirty_root):
    meta = load_meta(dirty_root, splits_csv=dirty_root / "none.csv")
    for c in CLASSES:
        assert sorted(meta.caption_id[meta.cls == c]) == ["a", "b", "take 2"]
    assert len(load_meta(dirty_root, splits_csv=dirty_root / "none.csv", clean=False)) == len(meta) + 1 + len(GENS)


def test_load_profiles_rejects_other_clip_table(tmp_path, monkeypatch):
    monkeypatch.setattr(profiles, "CACHE", tmp_path)
    idx, occ = np.arange(6), np.arange(3)
    np.savez(profiles.cache_path("D1_cnn_yt"), **{"IG|P": np.ones((6, 4)), "IG|idx": idx,
                                                 "Occlusion|P": np.ones((3, 4)), "Occlusion|idx": occ})
    assert set(profiles.load_profiles("D1_cnn_yt", idx, occ)) == {"IG", "Occlusion"}
    with pytest.raises(ValueError, match="innej tabeli"):
        profiles.load_profiles("D1_cnn_yt", idx + 1, occ)

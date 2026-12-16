"""Skrypt treningowy na małym syntetycznym FakeMusicCaps (CPU, sekundy)."""
import json

import pytest

from x5 import train_detector


def run(tiny_fmc, tmp_path, *args):
    out = tmp_path / "out"
    train_detector.main(["--data-root", str(tiny_fmc), "--out", str(out), "--fp-cache", "", "--audio-cache", "",
                         *args])
    return out


def test_d0_learns_synthetic_peaks(tiny_fmc, tmp_path):
    out = run(tiny_fmc, tmp_path, "--detector", "D0")
    assert (out / "D0_logistic_all.joblib").exists()
    res = json.loads((out / "train_D0_all.json").read_text())["result"]
    assert res["val_auc"] > 0.9
    assert {r["gen"] for r in res["test"]} == {"TTM01_MusicGen", "TTM02_MusicLDM", "TTM03_AudioLDM2",
                                               "TTM04_StableAudio", "TTM05_Mustango"}


def test_holdout_is_reported(tiny_fmc, tmp_path):
    out = run(tiny_fmc, tmp_path, "--detector", "D0", "--holdout", "TTM05_Mustango")
    res = json.loads((out / "train_D0_without_TTM05_Mustango.json").read_text())["result"]
    held = [r for r in res["test"] if r["held_out"]]
    assert [r["gen"] for r in held] == ["TTM05_Mustango"]


@pytest.mark.parametrize("detector,model", [("D1", "D1_cnn_all_t.pt"), ("D3", "D3_resnet18_all_t.pt")])
def test_spec_detectors_train_one_epoch(tiny_fmc, tmp_path, detector, model):
    out = run(tiny_fmc, tmp_path, "--detector", detector, "--epochs", "1", "--tag", "t")
    assert (out / model).exists()
    man = json.loads((out / f"train_{detector}_all_t.json").read_text())["run_manifest"]
    assert man["inputs"]["epochs"] == 1


@pytest.mark.parametrize("detector", ["D1", "D3"])
@pytest.mark.parametrize("multi", [[], ["--multiclass"]])
def test_seed_fixes_initial_weights(tiny_fmc, tmp_path, monkeypatch, detector, multi):
    """Ziarno musi być ustawione przed utworzeniem sieci, inaczej --seed nie obejmuje wag początkowych."""
    start = []
    monkeypatch.setattr(train_detector, "train_spec", lambda det, *_: start.append(
        {k: v.detach().cpu().clone() for k, v in det.net.state_dict().items()}))
    for seed in ("0", "0", "1"):
        run(tiny_fmc, tmp_path, "--detector", detector, *multi, "--seed", seed)
    same = [all(bool((start[0][k] == w[k]).all()) for k in w) for w in start[1:]]
    assert same == [True, False]


def test_holdout_must_be_in_classes(tiny_fmc, tmp_path):
    with pytest.raises(AssertionError):
        run(tiny_fmc, tmp_path, "--detector", "D0", "--classes", "real", "TTM01_MusicGen", "--holdout", "TTM02_MusicLDM")


def test_multiclass_d0_reports_confusion_of_the_held_out_generator(tiny_fmc, tmp_path):
    out = run(tiny_fmc, tmp_path, "--detector", "D0", "--multiclass", "--holdout", "TTM05_Mustango")
    res = json.loads((out / "train_D0_multi_without_TTM05_Mustango.json").read_text())["result"]
    assert res["labels"] == ["real", "TTM01_MusicGen", "TTM02_MusicLDM", "TTM03_AudioLDM2", "TTM04_StableAudio"]
    conf = res["confusion"]
    assert set(conf) == set(res["labels"]) | {"TTM05_Mustango"}                 # also the held-out generator
    for row in conf.values():
        assert set(row) == set(res["labels"]) and abs(sum(row.values()) - 1) < 1e-9
    # MusicLDM and AudioLDM2 share Mustango's 100 Hz grid in the synthetic data; Mustango never goes to real
    assert conf["TTM05_Mustango"]["real"] < 0.5
    assert res["val_balanced_accuracy"] > 0.5


def test_multiclass_d1_trains_one_epoch(tiny_fmc, tmp_path):
    out = run(tiny_fmc, tmp_path, "--detector", "D1", "--multiclass", "--epochs", "1", "--holdout", "TTM01_MusicGen",
              "--tag", "t")
    assert (out / "D1_cnn_multi_without_TTM01_MusicGen_t.pt").exists()
    res = json.loads((out / "train_D1_multi_without_TTM01_MusicGen_t.json").read_text())["result"]
    assert len(res["labels"]) == 5 and "TTM01_MusicGen" not in res["labels"]
    assert abs(sum(res["confusion"]["TTM01_MusicGen"].values()) - 1) < 1e-9

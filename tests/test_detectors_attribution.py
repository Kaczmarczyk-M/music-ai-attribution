import numpy as np
import pytest
import torch

from x5.attribution import METHODS, attr_deeplift, attr_gradcam, attr_ig, attr_occlusion, profiles, randomized
from x5.data import BAND, SR
from x5.detectors import D1_CFG, SPEC_MODELS, LogisticFakeprint, SpecDetector, d1_window, load
from x5.grid import COMMON_FREQS

N_WIN = int(D1_CFG["WIN_S"] * SR)


@pytest.fixture(scope="module", params=["cnn", "resnet18"])
def det(request):
    torch.manual_seed(0)
    d = SpecDetector("cpu", arch=request.param)
    for m in d.net.modules():            # losowe statystyki BN, żeby sieć nie była prawie stała
        if isinstance(m, torch.nn.BatchNorm2d):
            m.running_mean.normal_(0, 0.1)
            m.running_var.uniform_(0.5, 1.5)
    return d


@pytest.fixture(scope="module")
def spec(det):
    x = np.random.default_rng(0).standard_normal(N_WIN).astype(np.float32) * 0.1
    with torch.no_grad():
        return det.spec(torch.as_tensor(x[None]))


def test_d1_window_takes_fixed_window_and_pads():
    x = np.arange(10 * SR, dtype=np.float32)
    w = d1_window(x)
    assert len(w) == N_WIN and w[0] == int(D1_CFG["WIN_START_S"] * SR)
    short = d1_window(np.ones(SR, np.float32))
    assert len(short) == N_WIN and short[SR:].sum() == 0


def test_spec_is_standardised_on_common_grid(det, spec):
    assert spec.shape[:3] == (1, 1, len(COMMON_FREQS))
    assert np.allclose(det.freqs, COMMON_FREQS)
    assert abs(float(spec.mean())) < 1e-4 and abs(float(spec.std()) - 1) < 1e-2


def test_predict_proba_any_rate(det):
    x = np.random.default_rng(1).standard_normal(10 * 44_100).astype(np.float32) * 0.1
    p = det.predict_proba(x, 44_100)
    assert 0.0 <= p <= 1.0
    w = np.stack([d1_window(np.random.default_rng(k).standard_normal(10 * SR).astype(np.float32)) for k in range(3)])
    assert det.predict_windows(w).shape == (3,)


def test_names_and_cam_layer(det):
    assert det.name == ("D1_cnn" if det.arch == "cnn" else "D3_resnet18")
    layer = det.cam_layer()
    assert isinstance(layer, torch.nn.Module)


def test_ig_completeness(det, spec):
    """Suma IG ≈ f(s) − f(0) (aksjomat zupełności); przy 64 krokach błąd jest mały."""
    a = attr_ig(det.net, spec, steps=64)
    with torch.no_grad():
        gap = float(det.net(spec) - det.net(torch.zeros_like(spec)))
    assert abs(float(a.sum()) - gap) < 0.05 * abs(gap) + 1e-3


def test_deeplift_completeness(det, spec):
    a, delta = attr_deeplift(det.net, spec, return_delta=True)
    assert a.shape == spec.shape[-2:]
    assert delta < 1e-3


def test_gradcam_shape_and_sign(det, spec):
    cam = attr_gradcam(det.net, spec, det.cam_layer())
    assert cam.shape == spec.shape[-2:] and float(cam.min()) >= 0


def test_occlusion_matches_manual_drop(det, spec):
    prof = attr_occlusion(det.net, spec, det.freqs)
    in_band = (det.freqs >= BAND[0]) & (det.freqs <= BAND[1])
    assert (prof[~in_band] == 0).all()
    k = int(np.flatnonzero(in_band)[10])
    x = spec.clone()
    x[:, :, k] = 0
    with torch.no_grad():
        drop = float(det.net(spec) - det.net(x))
    assert np.isclose(prof[k], drop, atol=1e-4)


@pytest.mark.parametrize("method", METHODS)
def test_profiles_shape(det, method):
    w = np.random.default_rng(2).standard_normal((2, N_WIN)).astype(np.float32) * 0.1
    P = profiles(det, w, method)
    assert P.shape == (2, len(COMMON_FREQS)) and (P >= 0).all()


def test_randomized_changes_weights_not_original(det):
    before = [p.clone() for p in det.net.parameters()]
    r = randomized(det.net, seed=1)
    assert any(not torch.equal(a, b) for a, b in zip(before, r.parameters()))
    assert all(torch.equal(a, b) for a, b in zip(before, det.net.parameters()))


def test_logistic_fakeprint_weights_and_predict(tiny_fmc):
    from x5.signal.fakeprint import FP_FREQS, fakeprint
    r = np.random.default_rng(0)
    X = np.vstack([r.random((20, len(FP_FREQS))), r.random((20, len(FP_FREQS))) + 0.5])
    y = np.repeat([0, 1], 20)
    d = LogisticFakeprint(LogisticFakeprint.new_classifier().fit(X, y))
    assert d.weights.shape == (len(FP_FREQS),)
    x = r.standard_normal(8 * SR).astype(np.float32)
    assert np.isclose(d.predict(x), d.predict_fp(fakeprint(x))[0])


def test_load_registry(tmp_path):
    assert set(SPEC_MODELS) == {"D1_cnn", "D1_cnn_yt", "D3_resnet18_yt"}
    net = SpecDetector("cpu", arch="resnet18").net
    torch.save(net.state_dict(), tmp_path / SPEC_MODELS["D3_resnet18_yt"][1])
    d = load("D3", results=tmp_path)
    assert d.name == "D3_resnet18_yt" and d.arch == "resnet18"
    with pytest.raises(ValueError):
        load("D9", results=tmp_path)

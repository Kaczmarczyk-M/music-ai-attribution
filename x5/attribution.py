"""Mapy atrybucji detektorów spektrogramowych (A1) i ich profile częstotliwości.

Cztery metody z różnych rodzin, liczone na wejściu sieci, czyli znormalizowanym log-STFT [B, 1, F, T]:
  IG         Integrated Gradients, linia bazowa 0 (spektrogram jest standaryzowany per klip, więc 0 to średni poziom klipu)
  GradCAM    Grad-CAM na wskazanej warstwie konwolucyjnej, przeskalowany do rozmiaru wejścia
  Occlusion  zerowanie pojedynczych binów częstotliwości w całym oknie; od razu profil (spadek logitu)
  DeepLIFT   reguła rescale z Captum, linia bazowa 0 jak w IG
Profil = |atrybucja| zsumowana po czasie, bo piki dekodera są stałe w czasie. IG, Grad-CAM i okluzja to ten sam kod co
w notebooks/experiments.ipynb (krok 4).

    from x5.attribution import METHODS, profiles, randomized
    P = profiles(det, windows, "IG")       # det: SpecDetector, windows: okna audio [N, 80000]
"""
import copy

import numpy as np

from .data import BAND

METHODS = ["IG", "GradCAM", "Occlusion", "DeepLIFT"]


def attr_ig(net, s, steps=32, chunk=8):
    """Integrated Gradients z linią bazową 0. s: [1, 1, F, T] → mapa [F, T]."""
    import torch
    base, grads = torch.zeros_like(s), torch.zeros_like(s)
    for a in torch.linspace(0, 1, steps + 1, device=s.device)[1:].split(chunk):
        x = (base + a.view(-1, 1, 1, 1) * (s - base)).requires_grad_(True)
        grads += torch.autograd.grad(net(x).sum(), x)[0].sum(0, keepdim=True)
    return ((s - base) * grads / steps)[0, 0]


def last_conv(net):
    import torch.nn as nn
    return [m for m in net.modules() if isinstance(m, nn.Conv2d)][-1]


def attr_gradcam(net, s, layer=None):
    """Grad-CAM na `layer` (domyślnie ostatnia konwolucja), przeskalowany do rozmiaru wejścia. s: [1, 1, F, T]."""
    import torch
    import torch.nn.functional as F
    layer, acts = layer or last_conv(net), {}
    hook = layer.register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
    out = net(s)
    hook.remove()
    g = torch.autograd.grad(out.sum(), acts["a"])[0]
    cam = F.relu((g.mean((-2, -1), keepdim=True) * acts["a"]).sum(1, keepdim=True))
    return F.interpolate(cam, size=s.shape[-2:], mode="bilinear", align_corners=False)[0, 0]


def attr_occlusion(net, s, freqs, band=BAND, width=1, batch=128):
    """Okluzja pasm częstotliwości: każde pasmo `width` binów zerowane w całym oknie, zapisany spadek logitu.
    Zwraca od razu profil częstotliwości (zero poza pasmem analizy)."""
    import torch
    starts = np.flatnonzero((freqs >= band[0]) & (freqs <= band[1]))[::width]
    prof = np.zeros(s.shape[-2])
    with torch.no_grad():
        base = net(s).item()
        for ch in np.array_split(starts, int(np.ceil(len(starts) / batch))):
            x = s.repeat(len(ch), 1, 1, 1)
            for k, st in enumerate(ch):
                x[k, :, st:st + width] = 0
            for st, drop in zip(ch, base - net(x).cpu().numpy()):
                prof[st:st + width] = drop
    return prof


def _no_inplace(net):
    """Captum DeepLift nie obsługuje aktywacji in-place (timm ResNet ma ReLU(inplace=True))."""
    import torch.nn as nn
    for m in net.modules():
        if isinstance(m, nn.ReLU):
            m.inplace = False
    return net


def attr_deeplift(net, s, return_delta=False):
    """DeepLIFT (rescale) z linią bazową 0. s: [1, 1, F, T] → mapa [F, T] (i błąd zupełności, gdy return_delta)."""
    import torch
    from captum.attr import DeepLift
    a, delta = DeepLift(_no_inplace(net)).attribute(s, baselines=torch.zeros_like(s), return_convergence_delta=True)
    return (a[0, 0], float(delta.abs().max())) if return_delta else a[0, 0]


def profile(net, s, method, freqs, cam_layer=None):
    """Profil częstotliwości [F] jednej mapy: |atrybucja| zsumowana po czasie (okluzja daje profil wprost)."""
    if method == "Occlusion":
        return np.abs(attr_occlusion(net, s, freqs))
    fn = {"IG": attr_ig, "DeepLIFT": attr_deeplift,
          "GradCAM": lambda n, x: attr_gradcam(n, x, cam_layer)}[method]
    return np.abs(fn(net, s).detach().cpu().numpy()).sum(-1)


def profiles(det, windows, method, net=None):
    """Profile [N, F] dla okien audio [N, n] detektora `det` (SpecDetector). net: inna sieć na tym samym wejściu
    (np. z losowymi wagami do kontroli Adebayo)."""
    import torch
    net = net or det.net
    out = []
    for w in windows:
        with torch.no_grad():
            s = det.spec(torch.as_tensor(np.asarray(w, np.float32)[None], device=det.device))
        out.append(profile(net, s, method, det.freqs, det.cam_layer(net)))
    return np.stack(out).astype(np.float32)


def randomized(net, seed=0):
    """Kopia sieci z losowymi wagami (kontrola randomizacji modelu, Adebayo i in. 2018)."""
    import torch
    net_rand = copy.deepcopy(net).eval()
    torch.manual_seed(seed)
    for mod in net_rand.modules():
        if hasattr(mod, "reset_parameters"):
            mod.reset_parameters()
        if hasattr(mod, "reset_running_stats"):
            mod.reset_running_stats()
    return net_rand

"""K2 (Osoba 1): predicted decoder peaks of each generator, k · f_lat, or the measured list in contracts/peaks/.

    from x5.signal.peaks import predicted_peaks
    predicted_peaks("TTM01_MusicGen")               # 1000, 1050, …, 7000 Hz
    predicted_peaks("TTM01_MusicGen", shift=0.5)    # control grid between the peaks
"""
import json

import numpy as np

from ..data import BAND, CONTRACTS, GENS


def peaks_from_file(gen, contracts=CONTRACTS):
    """contracts/peaks/<gen>.json (list of Hz or records with freq_hz) or .csv with a freq_hz column. None if missing."""
    for p in [contracts / "peaks" / f"{gen}.json", contracts / "peaks" / f"{gen}.csv"]:
        if not p.exists():
            continue
        if p.suffix == ".csv":
            import pandas as pd
            return pd.read_csv(p).freq_hz.to_numpy(float)
        d = json.loads(p.read_text())
        if isinstance(d, dict):
            d = d.get("peaks", d.get("freq_hz", d))
        return np.array([x["freq_hz"] if isinstance(x, dict) else x for x in d], float)
    return None


def predicted_peaks(gen, band=BAND, shift=0.0):
    """Peaks from the contract file (cut to the band), without a file the calculator k · f_lat. shift = 0.5: control."""
    f = peaks_from_file(gen) if shift == 0 else None
    if f is not None:
        return f[(f >= band[0]) & (f <= band[1])]
    fl = GENS[gen]["f_lat"]
    if not fl:
        raise ValueError(f"{gen}: no f_lat and no peak file")
    k = np.arange(np.ceil(band[0] / fl), np.floor(band[1] / fl) + 1)
    return (k + shift) * fl

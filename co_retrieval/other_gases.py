"""A first look at ammonia (NH3): is its fingerprint there at all?

No full retrieval here, only an index, in the spirit of the "hyperspectral range index"
used for IASI ammonia (Van Damme et al., 2014; Whitburn et al., 2016). Clean scenes teach
us how all channels normally vary together (weather, ground, other gases). Then we ask of
each new spectrum: after allowing for that, how much does it look like extra ammonia?
"""
import urllib.request

import numpy as np

from .real_data import SAMPLES
from .spectroscopy import DATA, LINE, URL

FWHM = 0.5
NOISE_K = 0.05                    # keeps the covariance well behaved


def load():
    with np.load(SAMPLES / "other_gases.npz") as f:
        d = {k: f[k] for k in f.files}
    d["bt"] = d["bt"] / 100.0                       # stored as hundredths of a kelvin
    return d


def ammonia_fingerprint(channels, pressure_atm=0.9):
    """NH3 absorption near the ground, as each channel sees it (largest value = 1)."""
    path = DATA / "HITRAN2020.11"
    if not path.exists():
        DATA.mkdir(exist_ok=True)
        urllib.request.urlretrieve(URL.format(11), path)
    lines = np.fromfile(path, LINE)
    lines = lines[(lines["nu"] > 770) & (lines["nu"] < 1260) & (lines["S"] > 1e-23)]
    grid = np.arange(770, 1260, 0.005)
    k = np.zeros(grid.size)
    for q in lines:
        i, j = np.searchsorted(grid, [q["nu"] - 5, q["nu"] + 5])
        w = q["gamma_air"] * pressure_atm
        k[i:j] += q["S"] * w / np.pi / ((grid[i:j] - q["nu"]) ** 2 + w * w)
    seen = np.array([np.average(k, weights=np.exp(-0.5 * ((grid - c) / (FWHM / 2.3548)) ** 2))
                     for c in channels])
    return seen / seen.max()


def usual(bt):
    """Mean and inverse covariance of clean scenes."""
    return bt.mean(0), np.linalg.inv(np.cov(bt.T) + np.eye(bt.shape[1]) * NOISE_K ** 2)


def index(bt, normal, fingerprint):
    """About 0 +- 1 in clean air. Positive when the fingerprint shows up as absorption."""
    mean, inverse = normal
    return -(bt - mean) @ inverse @ fingerprint / np.sqrt(fingerprint @ inverse @ fingerprint)


def split(d, scene, seed=0):
    """Rows of one overpass: clean for learning, clean for testing, smoke."""
    here = np.where(d["scene"] == list(d["names"]).index(scene))[0]
    bt = d["bt"][here]
    # Drop spectra with a broken channel
    shape = bt - np.median(bt, axis=1, keepdims=True)
    off = np.abs(shape - np.median(shape, axis=0))
    here = here[(off < 12 * np.median(off, axis=0)).all(1)]
    clean, smoke = here[d["co"][here] < 2.8], here[d["co"][here] > 4.5]
    learn = np.random.default_rng(seed).random(clean.size) < 0.5
    return clean[learn], clean[~learn], smoke

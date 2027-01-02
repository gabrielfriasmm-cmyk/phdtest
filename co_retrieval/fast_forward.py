"""The same physics, computed at a few hundred wavenumbers instead of 17 000.

A channel is a weighted average over hundreds of fine wavenumbers, and most of them tell
the same story. So we look for a handful whose weighted average gives the same answer.
The idea is known as Optimal Spectral Sampling (Moncet et al., 2008, J. Atmos. Sci.).

How they are found: compute every fine wavenumber for a few hundred varied atmospheres,
then build each channel up from single wavenumbers, one at a time, with weights that may
not be negative, until the error is far below the instrument noise.
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import sparse
from scipy.optimize import nnls

from . import atmosphere as atm
from .forward import NOISE
from .real_forward import RealForward
from .spectroscopy import DATA


class _Everything:
    """Stands in for the instrument blur and blurs nothing."""
    def __matmul__(self, spectrum):
        return spectrum


def _fine_spectra(job):
    channels, met, seed = job
    from .real_data import S_CO_REAL                     # (imported here to avoid a loop)
    from .two_beliefs import draw_ln_co
    rng, model = np.random.default_rng(seed), RealForward(channels)
    model.ils, zero, out = _Everything(), np.zeros(atm.N_LAYERS), []
    for q, T, Ts, ps in met:
        sza = rng.uniform(0, 85) if rng.random() < 0.5 else None
        out.append(model.over(ps, sza).run(
            draw_ln_co(rng, S_CO_REAL, 0.5), q + 1.5 * rng.multivariate_normal(zero, atm.S_H2O),
            T + 1.5 * rng.multivariate_normal(zero, atm.temperature_covariance(T)),
            Ts + rng.normal(0, 10), 1 / np.cos(np.radians(rng.uniform(0, 50))),
            emissivity=rng.uniform(0.9, 1.0)))
    return np.array(out, "f4")


def _solve(job):
    """Add one wavenumber at a time, the most helpful first, until the channel is right."""
    fine, target, tolerance = job
    chosen, w = [], np.zeros(0)
    for _ in range(80):
        left = target - fine[:, chosen] @ w
        if np.sqrt(np.mean(left ** 2)) < tolerance:
            break
        pull = left @ fine / np.linalg.norm(fine, axis=0)
        pull[chosen] = -np.inf
        chosen.append(int(np.argmax(pull)))
        w, _ = nnls(fine[:, chosen] / NOISE, target / NOISE)
        chosen, w = [c for c, q in zip(chosen, w) if q > 0], w[w > 0]
    weights = np.zeros(fine.shape[1])
    weights[chosen] = w
    return weights


def find_nodes(data, n=400, seed=11, tolerance=0.01):
    """Returns (indices into the fine grid, weights: channels x nodes)."""
    rng = np.random.default_rng(seed)
    usable = rng.choice(np.where(data["train_ps"] > 700)[0], n)
    met = [(data["train_ln_h2o"][i], data["train_T"][i], data["train_Ts"][i], data["train_ps"][i])
           for i in usable]
    channels, blocks = data["channels"], np.array_split(np.arange(n), 8)
    ils = RealForward(channels).ils
    with ProcessPoolExecutor(4) as pool:
        fine = np.vstack(list(pool.map(_fine_spectra, [
            (channels, [met[i] for i in b], [seed, j]) for j, b in enumerate(blocks)]))).astype(float)
        near = [ils[c].indices for c in range(len(channels))]
        target = ils @ fine.T
        found = list(pool.map(_solve, [(fine[:, k], target[c], tolerance * NOISE)
                                       for c, k in enumerate(near)]))
    weights = np.zeros((len(channels), fine.shape[1]))
    for c, (k, w) in enumerate(zip(near, found)):
        weights[c, k] = w
    nodes = np.where(weights.any(0))[0]
    return nodes, weights[:, nodes]


class FastForward(RealForward):
    """Drop-in replacement for RealForward."""

    def __init__(self, channels):
        path = DATA / "fast_nodes_v1.npz"
        if path.exists() and np.array_equal(np.load(path)["channels"], channels):
            f = np.load(path)
            nodes, weights = f["nodes"], f["weights"]
        else:
            print("choosing the wavenumbers that matter (once) ...")
            from .real_data import load                  # weather from outside the Amazon box
            nodes, weights = find_nodes({**load()[0], "channels": channels})
            np.savez(path, channels=channels, nodes=nodes, weights=weights)
        super().__init__(channels)
        self.table = self.table[..., nodes].copy()
        self.nu = self.nu[nodes]
        self.ils = sparse.csr_matrix(weights.astype("f4"))

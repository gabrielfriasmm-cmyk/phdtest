"""Real IASI spectra, the weather that goes with them, and training scenes.

The file sample/amazon_2024-09-05.npz was made by tools/build_sample.py. It holds
2000 cloud-screened night spectra over South America (around 01 UTC, 5 September 2024).
"""
import pathlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np

from . import atmosphere as atm
from .forward import NOISE
from .hybrid import hybrid_retrieve
from .oe import retrieve
from .real_forward import RealForward

SAMPLE = pathlib.Path(__file__).resolve().parent.parent / "sample" / "amazon_2024-09-05.npz"

# A wider prior than before, because smoke can raise CO several times over near the
# ground: 70 % at the surface, 50 % at 800 hPa and 30 % above 600 hPa. SOFRID uses
# similar numbers (De Wachter et al., 2012).
_sigma = np.interp(-atm.P, [-1000, -800, -600], [0.7, 0.5, 0.3])
S_CO_REAL = np.outer(_sigma, _sigma) * atm.correlation(atm.P, atm.CO_CORR_HPA)


@dataclass
class RealScene:
    """What we know about one sounding. For real data there is no "truth" in here."""
    ln_h2o_met: np.ndarray
    T_met: np.ndarray
    Ts_met: float
    ps: float                       # surface pressure, hPa
    secant: float
    ln_co: np.ndarray = None        # the rest is filled in for simulated scenes only
    ln_h2o: np.ndarray = None
    T: np.ndarray = None
    Ts: float = None
    S_co: np.ndarray = None

    def __post_init__(self):
        self.S_co = S_CO_REAL


def load():
    """Return (data dictionary, list of scenes). Spectra are in data["radiance"]."""
    with np.load(SAMPLE) as f:
        d = {k: np.asarray(f[k], float) for k in f.files}
    scenes = [RealScene(q, T, Ts, ps, 1 / np.cos(np.radians(v))) for q, T, Ts, ps, v in
              zip(d["ln_h2o"], d["T"], d["Ts"], d["ps"], d["vza"])]
    return d, scenes


def _run_parallel(work, jobs):
    with ProcessPoolExecutor() as pool:
        return [r for block in pool.map(work, jobs) for r in block]


_models = {}


def _model(channels):
    """Each worker process loads the big table once."""
    key = tuple(channels)
    if key not in _models:
        _models[key] = RealForward(channels)
    return _models[key]


# ---------- training scenes: real weather from elsewhere + invented CO ----------
def _simulate(job):
    channels, met, seed = job
    rng, model, out = np.random.default_rng(seed), _model(channels), []
    zero = np.zeros(atm.N_LAYERS)
    for q, T, Ts, ps in met:
        s = RealScene(q, T, Ts, ps, 1 / np.cos(np.radians(rng.uniform(0, 35))))
        s.ln_co = rng.multivariate_normal(np.log(atm.CO_PRIOR), S_CO_REAL)
        s.ln_h2o = q + rng.multivariate_normal(zero, atm.S_H2O)
        s.T = T + rng.multivariate_normal(zero, atm.temperature_covariance(T))
        s.Ts = Ts + rng.normal(0, atm.TS_SIGMA)
        y = model.over(ps).run(s.ln_co, s.ln_h2o, s.T, s.Ts, s.secant,
                               emissivity=rng.uniform(0.94, 1.0))
        out.append((s, y + rng.normal(0, NOISE, y.size)))
    return out


def simulate_training(data, n, seed=1):
    """n scenes using weather profiles from OUTSIDE the region we test on."""
    rng = np.random.default_rng(seed)
    usable = np.where(data["train_ps"] > 700)[0]
    met = [(data["train_ln_h2o"][i], data["train_T"][i], data["train_Ts"][i],
            data["train_ps"][i]) for i in rng.choice(usable, n)]
    blocks = np.array_split(np.arange(n), 40)
    seeds = np.random.SeedSequence(seed).spawn(40)
    _model(data["channels"])                            # build the table once if needed
    out = _run_parallel(_simulate, [(data["channels"], [met[i] for i in b], s)
                                    for b, s in zip(blocks, seeds)])
    return [s for s, _ in out], np.array([y for _, y in out])


# ---------- run a retrieval on many spectra ----------
def _retrieve(job):
    channels, scenes, Y, guesses, familiar = job
    model, out = _model(channels), []
    for i, (s, y) in enumerate(zip(scenes, Y)):
        here = model.over(s.ps)
        if guesses is None:
            r, route = retrieve(here, y, s), "full"
        else:
            h = hybrid_retrieve(here, y, s, guesses[i], familiar[i])
            r, route = h.result, h.route
        r.real_column = here.co_column(r.x[:atm.N_LAYERS])
        r.residual = (y - here.run(*np.split(r.x[:-1], 3), r.x[-1], s.secant)) / NOISE
        r.route = route
        out.append(r)
    return out


def retrieve_many(data, scenes, guesses=None, familiar=None):
    """Full optimal estimation, or the hybrid when first guesses are given."""
    _model(data["channels"])
    jobs = [(data["channels"], [scenes[i] for i in b], data["radiance"][b],
             None if guesses is None else guesses[b],
             None if guesses is None else familiar[b])
            for b in np.array_split(np.arange(len(scenes)), 40)]
    return _run_parallel(_retrieve, jobs)

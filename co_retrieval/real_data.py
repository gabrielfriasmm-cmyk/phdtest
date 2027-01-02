"""Real IASI spectra, the weather that goes with them, and training scenes.

sample/amazon_2024-09-05.npz (made by tools/build_sample.py) holds 2000 cloud-screened
night spectra over South America, around 01 UTC on 5 September 2024. The day_*.npz files
(made by tools/build_days.py) each hold 2500 from around the world on one day of 2026.
"""
import pathlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np

from . import atmosphere as atm
from .forward import NOISE
from .fast_forward import FastForward
from .hybrid import hybrid_retrieve
from .oe import retrieve
from .real_forward import RealForward
from .two_beliefs import draw_ln_co, hybrid_two, retrieve_two

SAMPLES = pathlib.Path(__file__).resolve().parent.parent / "sample"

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
    sza: float = None               # Sun's angle from straight up; None at night

    def __post_init__(self):
        self.S_co = S_CO_REAL


def load(name="amazon_2024-09-05", every=1):
    """Return (data dictionary, list of scenes). Spectra are in data["radiance"]."""
    with np.load(SAMPLES / f"{name}.npz") as f:
        d = {k: np.asarray(f[k], float) for k in f.files}
    for k in d:                                     # keep every n-th spectrum
        if k != "channels" and not k.startswith("train_"):
            d[k] = d[k][::every]
    scenes = [RealScene(q, T, Ts, ps, 1 / np.cos(np.radians(v))) for q, T, Ts, ps, v in
              zip(d["ln_h2o"], d["T"], d["Ts"], d["ps"], d["vza"])]
    for s, angle in zip(scenes, d.get("sza", [])):
        s.sza = angle if angle < 90 else None
    return d, scenes


def _run_parallel(work, jobs):
    with ProcessPoolExecutor() as pool:
        return [r for block in pool.map(work, jobs) for r in block]


_models = {}


def _model(channels, fast=False):
    """Each worker process loads the big table once."""
    key = (fast, *channels)
    if key not in _models:
        _models[key] = (FastForward if fast else RealForward)(channels)
    return _models[key]


# ---------- training scenes: real weather from elsewhere + invented CO ----------
def _simulate(job):
    channels, met, seed, smoke = job
    rng, model, out = np.random.default_rng(seed), _model(channels), []
    zero = np.zeros(atm.N_LAYERS)
    for q, T, Ts, ps in met:
        s = RealScene(q, T, Ts, ps, 1 / np.cos(np.radians(rng.uniform(0, 35))))
        s.ln_co = draw_ln_co(rng, S_CO_REAL, smoke)
        s.ln_h2o = q + rng.multivariate_normal(zero, atm.S_H2O)
        s.T = T + rng.multivariate_normal(zero, atm.temperature_covariance(T))
        s.Ts = Ts + rng.normal(0, atm.TS_SIGMA)
        y = model.over(ps).run(s.ln_co, s.ln_h2o, s.T, s.Ts, s.secant,
                               emissivity=rng.uniform(0.94, 1.0))
        out.append((s, y + rng.normal(0, NOISE, y.size)))
    return out


def simulate_training(data, n, seed=1, smoke=0.0):
    """n scenes using weather profiles from OUTSIDE the region we test on.
    `smoke` is the share of scenes drawn from the smoke prior."""
    rng = np.random.default_rng(seed)
    usable = np.where(data["train_ps"] > 700)[0]
    met = [(data["train_ln_h2o"][i], data["train_T"][i], data["train_Ts"][i],
            data["train_ps"][i]) for i in rng.choice(usable, n)]
    blocks = np.array_split(np.arange(n), 40)
    seeds = np.random.SeedSequence(seed).spawn(40)
    _model(data["channels"])                            # build the table once if needed
    out = _run_parallel(_simulate, [(data["channels"], [met[i] for i in b], s, smoke)
                                    for b, s in zip(blocks, seeds)])
    return [s for s, _ in out], np.array([y for _, y in out])


# ---------- run a retrieval on many spectra ----------
def _retrieve(job):
    channels, scenes, Y, guesses, familiar, two, fast = job
    model, out = _model(channels, fast), []
    for i, (s, y) in enumerate(zip(scenes, Y)):
        here = model.over(s.ps, s.sza)
        if guesses is None:
            r = (retrieve_two if two else retrieve)(here, y, s)
            r.route = "full"
        elif two:
            r = hybrid_two(here, y, s, guesses[i], familiar[i])
        else:
            h = hybrid_retrieve(here, y, s, guesses[i], familiar[i])
            r = h.result
            r.route = h.route
        r.air = here.air
        r.real_column = here.co_column(r.x[:atm.N_LAYERS])
        r.residual = (y - here.run(*np.split(r.x[:-1], 3), r.x[-1], s.secant)
                      - (r.tilt if two else 0)) / NOISE
        out.append(r)
    return out


def retrieve_many(data, scenes, guesses=None, familiar=None, two=False, fast=False):
    """Full optimal estimation, or the hybrid when first guesses are given.
    two=True uses both beliefs, "normal air" and "smoke" (see two_beliefs.py).
    fast=True computes only the wavenumbers that matter (see fast_forward.py)."""
    _model(data["channels"], fast)
    jobs = [(data["channels"], [scenes[i] for i in b], data["radiance"][b],
             None if guesses is None else guesses[b],
             None if guesses is None else familiar[b], two, fast)
            for b in np.array_split(np.arange(len(scenes)), 40)]
    return _run_parallel(_retrieve, jobs)


def trustworthy(scenes, results, max_chi2=1.0, max_cooling=5.0, max_warming=5.0,
                max_warming_by_day=15.0):
    """Quality flag that needs no cloud camera. An answer passes if it converged, fits the
    spectrum, and did not need a ground temperature far from the forecast. A cloud hides
    the warm ground, so the retrieval "explains" it with ground that is much too cold.
    In sunshine real ground is often warmer than the forecast, which is no sign of cloud."""
    def passes(s, r):
        warmer = r.x[-1] - s.Ts_met
        limit = max_warming if s.sza is None else max_warming_by_day
        return r.converged and r.chi2 < max_chi2 and -max_cooling < warmer < limit
    return np.array([passes(s, r) for s, r in zip(scenes, results)])

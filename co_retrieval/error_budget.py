"""How wrong can the CO column be? Every known cause, one at a time.

The error bar from optimal estimation covers the noise, what the instrument cannot see,
and the weather. It does NOT cover mistakes in the forward model itself. Here we make each
of those mistakes on purpose, by a believable amount, and watch the column move.
"""
from dataclasses import dataclass

import numpy as np

from . import atmosphere as atm
from .forward import NOISE, brightness_temperature, instrument_matrix, planck_dT
from .oe import CO, run_model
from .real_data import _model, _run_parallel
from .real_forward import EMISSIVITY, Column, P_ALL, T_GRID
from .spectroscopy import NU_FINE, cross_section, read_lines
from .two_beliefs import P_SMOKE, draw_ln_co, retrieve_two, tilt_signal

NOTHING = dict(strength=0, width=0, water=0, self_cont=0, co2_n2o=0, blur=0, emissivity=0,
               pressure=0, offset=0)

TABLE_KEYS = ("strength", "water", "co2_n2o", "self_cont")     # order of the gas groups


@dataclass
class Source:
    label: str
    size: str                        # the 1-sigma uncertainty, in words
    key: str
    amount: float
    everywhere: bool                 # True: same sign in every spectrum, so averaging never helps


SOURCES = [
    Source("CO line strength", "2.5 %", "strength", 0.025, True),
    Source("CO line width", "5 %", "width", 0.05, True),
    Source("Water lines and foreign continuum", "5 %", "water", 0.05, True),
    Source("Water self continuum", "10 %", "self_cont", 0.10, True),
    Source("CO2, N2O, O3 and N2 together", "2 %", "co2_n2o", 0.02, True),
    Source("Width of the instrument's blur", "1 %", "blur", 0.01, True),
    Source("Calibration", "0.2 K", "offset", 0.2, True),
    Source("Surface emissivity", "0.02", "emissivity", 0.02, False),
    Source("Surface pressure", "5 hPa", "pressure", 5.0, False),
]

_wide = {}


def _co_line_width_effect():
    """Change of the CO table for lines 1 % wider."""
    if "table" not in _wide:
        lines = read_lines("CO")
        wider = lines.copy()
        wider["gamma_air"] *= 1.01
        _wide["table"] = np.array([[cross_section("CO", p, T, wider) - cross_section("CO", p, T, lines)
                                    for T in T_GRID] for p in P_ALL]).astype("f4") * 1e20
    return _wide["table"]


class _WrongTable:
    """Looks like the big cross-section table, but scales what is read from it.
    (A changed copy of the whole table would cost 100 MB for every mistake.)"""

    def __init__(self, table, e):
        self.table, self.width = table, e["width"] / 0.01
        self.scale = np.array([1 + e[k] for k in TABLE_KEYS], "f4")[:, None, None]

    def __getitem__(self, place):
        out = self.table[place]
        if self.width:
            out[0] += np.float32(self.width) * _co_line_width_effect()[place[1:]]
        return out * self.scale


class _WrongColumn(Column):
    emissivity = EMISSIVITY

    def run(self, *args, emissivity=None, jacobian=False):
        return super().run(*args, emissivity=emissivity or self.emissivity, jacobian=jacobian)


class WrongModel:
    """The forward model with mistakes made on purpose; see NOTHING for their names."""

    def __init__(self, model, **errors):
        self.errors = {**NOTHING, **errors}
        self.channels, self.ils, self.nu = model.channels, model.ils, model.nu
        self.table = _WrongTable(model.table, self.errors)
        if self.errors["blur"]:
            self.ils = instrument_matrix(model.channels, 0.5 * (1 + self.errors["blur"]))

    def over(self, ps, sza=None):
        here = _WrongColumn(self, ps + self.errors["pressure"], sza)
        here.emissivity = min(EMISSIVITY + self.errors["emissivity"], 1.0)
        return here


def add_offset(channels, y, kelvin):
    """What the spectrum would be if the calibration were off by this much."""
    return y + kelvin * planck_dT(channels, brightness_temperature(y, channels))


def add_cloud(model, y, scene, cover=0.05, top_hpa=700.0):
    """Hide a small part of the view behind a thick cloud with its top at this pressure."""
    T_top = np.interp(-top_hpa, -atm.P, scene.T_met)
    cloud = model.over(top_hpa).run(np.log(atm.CO_PRIOR), scene.ln_h2o_met, scene.T_met, T_top,
                                    scene.secant, emissivity=1.0)
    return (1 - cover) * y + cover * cloud


def noise_part(here, r, scene):
    """Column error from noise alone, as a fraction of the column."""
    _, K = run_model(here, r.x, scene.secant)
    gain = r.S_hat @ K.T / NOISE ** 2
    if r.tilt is not None:                             # the tilt also widens S_e
        t = tilt_signal(here.channels, K, r.x[-1])
        gain = r.S_hat @ K.T @ np.linalg.inv(np.eye(t.size) * NOISE ** 2 + np.outer(t, t))
    amount = np.exp(r.x[CO]) * here.air
    return NOISE * np.linalg.norm(amount @ gain[CO]) / here.co_column(r.x[CO])


def reported_error(here, r):
    """The retrieval's own error bar, as a fraction of the column."""
    amount = np.exp(r.x[CO]) * here.air
    return np.sqrt(amount @ r.S_hat[CO, CO] @ amount) / here.co_column(r.x[CO])


def _budget(job):
    channels, scenes, Y = job
    right = _model(channels)
    wrong = {s.key: WrongModel(right, **{s.key: s.amount}) for s in SOURCES if s.key != "offset"}
    rows = []
    for s, y in zip(scenes, Y):
        here = right.over(s.ps, s.sza)
        base = retrieve_two(here, y, s)
        column = here.co_column(base.x[CO])
        relative = lambda model, spectrum: (
            lambda h: h.co_column(retrieve_two(h, spectrum, s).x[CO]) / column - 1)(model.over(s.ps, s.sza))
        row = [relative(wrong[q.key], y) if q.key != "offset"
               else relative(right, add_offset(channels, y, q.amount)) for q in SOURCES]
        # A cloud only ever does one thing: it hides. So its sign is kept, and it is not in the total.
        cloud = relative(right, add_cloud(right, y, s))
        rows.append(row + [cloud, noise_part(here, base, s),
                           reported_error(here, base)])
    return rows


def budget(data, scenes, pick):
    """Relative column change for each source (rows: spectra). The last three columns are:
    5 % hidden cloud, noise alone, and the error bar that the retrieval itself reports."""
    _model(data["channels"])
    jobs = [(data["channels"], [scenes[i] for i in b], data["radiance"][b])
            for b in np.array_split(pick, 16) if len(b)]
    return np.array(_run_parallel(_budget, jobs))


def extra_error(rows, everywhere=None):
    """Typical size of the model mistakes together (root of the summed squares).
    everywhere=True keeps only those shared by all spectra, False only the others."""
    keep = [i for i, s in enumerate(SOURCES) if everywhere is None or s.everywhere == everywhere]
    return float(np.sqrt((np.median(np.abs(rows[:, keep]), axis=0) ** 2).sum()))


def _trial(job):
    channels, scenes, seed, mistakes = job
    rng, right, rows = np.random.default_rng(seed), _model(channels), []
    for s in scenes:
        errors = {q.key: rng.normal(0, q.amount) for q in SOURCES} if mistakes else {}
        offset = errors.pop("offset", 0.0)
        ln_co = draw_ln_co(rng, s.S_co, P_SMOKE)
        zero = np.zeros(atm.N_LAYERS)
        here = WrongModel(right, **errors).over(s.ps, s.sza)
        y = here.run(ln_co, s.ln_h2o_met + rng.multivariate_normal(zero, atm.S_H2O),
                     s.T_met + rng.multivariate_normal(zero, atm.temperature_covariance(s.T_met)),
                     s.Ts_met + rng.normal(0, atm.TS_SIGMA), s.secant)
        y = add_offset(channels, y + rng.normal(0, NOISE, y.size), offset)
        r = retrieve_two(right.over(s.ps, s.sza), y, s)
        rows.append((here.co_column(ln_co), right.over(s.ps).co_column(r.x[CO]),
                     reported_error(right.over(s.ps), r)))
    return rows


def trial(data, scenes, pick, mistakes, seed=0):
    """Invent the truth, make every mistake at random, retrieve. Columns of the answer:
    true CO column, retrieved CO column, reported relative error."""
    _model(data["channels"])
    blocks = [b for b in np.array_split(pick, 16) if len(b)]
    return np.array(_run_parallel(_trial, [(data["channels"], [scenes[i] for i in b], [seed, j], mistakes)
                                           for j, b in enumerate(blocks)]))

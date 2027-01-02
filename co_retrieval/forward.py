"""Step 3. The forward model F(x): from an atmosphere to the spectrum seen in space.

Clear-sky, night-time, plane-parallel thermal radiative transfer, followed by
an IASI-like instrument (0.5 cm-1 Gaussian resolution, 0.25 cm-1 sampling).
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import sparse

from . import atmosphere as atm
from .spectroscopy import C2, DATA, GASES, NU_FINE, cross_section, read_lines

C1 = 1.191043e-8                                 # W m-2 sr-1 (cm-1)-4
CHANNELS = np.arange(2143.0, 2181.01, 0.25)      # IASI channels used by ULIRS and FORLI
NOISE = 2.0e-5       # W/(m2 sr cm-1); 2 nW/(cm2 sr cm-1), the size quoted for ULIRS
T_GRID = np.arange(180.0, 331.0, 10.0)
EMISSIVITY = 0.98    # value assumed by the retrieval


def planck(nu, T):
    return C1 * nu ** 3 / (np.exp(C2 * nu / T) - 1)


def planck_dT(nu, T):
    e = np.exp(C2 * nu / T)
    return C1 * nu ** 3 * e * C2 * nu / T ** 2 / (e - 1) ** 2


def instrument_matrix(channels=CHANNELS, fwhm=0.5):
    """Rows are channels: each is a normalised Gaussian over the fine grid."""
    s = fwhm / 2.3548
    d = channels[:, None] - NU_FINE[None, :]
    w = np.exp(-0.5 * (d / s) ** 2) * (np.abs(d) < 1.0)
    return sparse.csr_matrix((w / w.sum(1, keepdims=True)).astype("f4"))


def radiative_transfer(tau, dtau_dT, dtau_dlnco, dtau_dlnh2o, T, Ts, emissivity, ils,
                       jacobian, sun=None, sun_path=1.0, nu=NU_FINE):
    """Follow the light from the ground to space, then blur it to the instrument.

    tau: optical depth for (gas group, layer, wavenumber). The next three arguments
    say how the total optical depth reacts to temperature, ln(CO) and ln(H2O).
    sun: sunlight reaching the top of the air, as the radiance a perfectly white ground
    would reflect (None at night). sun_path: its slant path divided by the satellite's.
    nu: the wavenumbers to compute."""
    n = T.size
    tr = np.exp(-tau.sum(0))                                     # layer transmittance
    B = planck(nu, T[:, None]).astype("f4")
    Bs = planck(nu, Ts).astype("f4")

    # Going down: emission by the air that reaches the ground
    down = np.zeros((n + 1, nu.size), "f4")                 # down[n] = space = 0
    for i in range(n - 1, -1, -1):
        down[i] = down[i + 1] * tr[i] + B[i] * (1 - tr[i])
    # Going up: surface emission + reflected air emission, then layer by layer
    up = np.zeros_like(down)
    up[0] = emissivity * Bs + (1 - emissivity) * down[0]
    if sun is not None:                                          # sunlight crosses the air twice
        sunlight = ((1 - emissivity) * sun * np.exp(-tau.sum((0, 1)) * sun_path)).astype("f4")
        up[0] += sunlight
    for i in range(n):
        up[i + 1] = up[i] * tr[i] + B[i] * (1 - tr[i])
    y = ils @ up[n]
    if not jacobian:
        return y

    above = np.ones_like(down)                                   # layer top -> space
    for i in range(n - 1, -1, -1):
        above[i] = above[i + 1] * tr[i]
    below = np.ones_like(down)                                   # layer base -> ground
    for i in range(n):
        below[i + 1] = below[i] * tr[i]
    reflect = (1 - emissivity) * above[0]
    # Effect of one extra unit of optical depth in each layer
    d_tau = tr * (above[1:] * (B - up[:-1]) + reflect * below[:-1] * (B - down[1:]))
    if sun is not None:                                          # more air on the way down
        d_tau = d_tau - sun_path * sunlight * above[0]
    # Effect of making each layer glow a little more
    d_B = (1 - tr) * (above[1:] + reflect * below[:-1])
    K = np.empty((ils.shape[0], 3 * n + 1))
    K[:, :n] = ils @ (d_tau * dtau_dlnco).T
    K[:, n:2 * n] = ils @ (d_tau * dtau_dlnh2o).T
    K[:, 2 * n:3 * n] = ils @ (d_tau * dtau_dT + d_B * planck_dT(nu, T[:, None])).T
    K[:, -1] = ils @ (emissivity * above[0] * planck_dT(nu, Ts))
    return y, K


def _table_for_layer(i):
    """Cross-sections (times 1e20) of CO, H2O and the fixed-gas mix for one layer."""
    lines = {g: read_lines(g) for g in GASES}
    out = np.zeros((3, T_GRID.size, NU_FINE.size), "f4")
    for j, T in enumerate(T_GRID):
        k = {g: 1e20 * cross_section(g, atm.P[i], T, lines[g]) for g in GASES}
        out[0, j], out[1, j] = k["CO"], k["H2O"]
        out[2, j] = (atm.FIXED["CO2"] * k["CO2"] + atm.FIXED["N2O"] * k["N2O"]
                     + atm.O3_VMR[i] * k["O3"])
    return out


class ForwardModel:
    def __init__(self):
        self.table = self._load_table()
        self.ils = instrument_matrix()
        self.calls = 0                            # counts model runs, our unit of cost

    @staticmethod
    def _load_table():
        """Cross-sections for (group, layer, temperature, wavenumber)."""
        path = DATA / "xsec_table_v1.npy"
        if not path.exists():
            for gas in GASES:
                read_lines(gas)                    # make sure the files are downloaded
            print("building the cross-section table (once, a minute or a few) ...")
            with ProcessPoolExecutor() as pool:
                out = np.stack(list(pool.map(_table_for_layer, range(atm.N_LAYERS))), axis=1)
            np.save(path, out)
        return np.load(path)

    def _optical_depths(self, ln_co, ln_h2o, T, secant):
        j = np.clip(np.searchsorted(T_GRID, T) - 1, 0, T_GRID.size - 2)
        w = ((T - T_GRID[j]) / 10.0).astype("f4")[:, None]
        i = np.arange(atm.N_LAYERS)
        lo, hi = self.table[:, i, j], self.table[:, i, j + 1]
        air = (atm.AIR * secant * 1e-20)[:, None]
        amount = np.stack([np.exp(ln_co)[:, None] * air, np.exp(ln_h2o)[:, None] * air,
                           np.broadcast_to(air, (atm.N_LAYERS, 1))]).astype("f4")
        tau = ((1 - w) * lo + w * hi) * amount
        dtau_dT = ((hi - lo) / 10.0 * amount).sum(0)
        return tau, dtau_dT

    def run(self, ln_co, ln_h2o, T, Ts, secant, emissivity=EMISSIVITY, jacobian=False):
        """Return the spectrum, and optionally K = dF/dx for x = [ln CO, ln H2O, T, Ts]."""
        self.calls += 1
        tau, dtau_dT = self._optical_depths(ln_co, ln_h2o, T, secant)
        return radiative_transfer(tau, dtau_dT, tau[0], tau[1], T, Ts, emissivity, self.ils,
                                  jacobian)

    def observe(self, scene, rng):
        """Simulated measurement: the true scene plus random instrument noise."""
        y = self.run(scene.ln_co, scene.ln_h2o, scene.T, scene.Ts, scene.secant,
                     scene.emissivity)
        return y + rng.normal(0, NOISE, y.size)


def brightness_temperature(y, nu=CHANNELS):
    return C2 * nu / np.log(1 + C1 * nu ** 3 / y)

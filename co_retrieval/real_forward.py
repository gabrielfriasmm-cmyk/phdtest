"""The forward model again, upgraded for REAL spectra.

What real data demanded, compared with forward.py:
  * smooth "continuum" absorption by water vapour (MT_CKD) and nitrogen
  * a surface pressure that follows the terrain
  * one extra layer for the air above 50 hPa
  * only the IASI channels that the data file contains
"""
import urllib.request
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.io import netcdf_file

from . import atmosphere as atm
from .forward import C2, NU_FINE, instrument_matrix, planck, radiative_transfer
from .spectroscopy import DATA, GASES, cross_section, read_lines

T_GRID = np.arange(170.0, 341.0, 10.0)
N = atm.N_LAYERS
P_ALL = np.append(atm.P, 20.0)                     # 20 layers + "everything above 50 hPa"
AIR_TOP = atm.AIR[0] * 50.0 / (atm.P_EDGE[0] - atm.P_EDGE[1])
CO_TOP, H2O_TOP, O3_TOP = 20e-9, 4.5e-6, 5e-6      # fixed mixing ratios up there
CO2_2024, N2O_2024 = 423e-6, 338e-9
EMISSIVITY = 0.975
# The Sun seen from Earth near 4.6 um: a 5700 K glow filling 6.8e-5 steradian. Its own
# narrow absorption lines are ignored (a few per cent of an already small term).
SUN_T, SUN_SOLID_ANGLE = 5700.0, 6.8e-5

MTCKD_URL = ("https://raw.githubusercontent.com/AER-RC/MT_CKD_H2O/"
             "3e043b491a996a9679c65a45a57a3ec4317e9e79/data/absco-ref_wv-mt-ckd.nc")

# N2 collision-induced absorption at 272 K and 228 K, 1/(cm amagat2).
# Lafferty et al. (1996), as tabulated in LBLRTM.
N2_NU = 1997.784896 + 3.981461525 * np.arange(35, 49)
N2_272 = 1e-8 * np.array([5.57, 6.35, 7.23, 8.20, 9.27, 10.5, 11.8, 13.2, 14.8, 16.5,
                          18.4, 20.4, 22.7, 25.1])
N2_228 = 1e-8 * np.array([4.67, 5.21, 5.83, 6.52, 7.29, 8.17, 9.15, 10.3, 11.5, 12.9,
                          14.4, 16.1, 18.0, 20.2])


def n2_continuum(p_hpa, T):
    """Absorption per air molecule (cm2) from colliding N2 and O2."""
    f = (1 / T - 1 / 272) / (1 / 228 - 1 / 272)
    k = np.interp(NU_FINE, N2_NU, N2_272 * (N2_228 / N2_272) ** f)
    amagat = p_hpa / 1013.25 * 273.15 / T
    partners = 0.781 + 0.209 * (1.294 - 0.4545 * T / 296)
    return 0.781 * k / 2.6868e19 * amagat * partners


def h2o_continuum(p_hpa, T):
    """(foreign, self) absorption per water molecule; self is per unit mixing ratio."""
    path = DATA / "mt_ckd_h2o.nc"
    if not path.exists():
        urllib.request.urlretrieve(MTCKD_URL, path)
    with netcdf_file(path, mmap=False) as f:
        nu = f.variables["wavenumbers"][:]
        near = (nu > 2100) & (nu < 2230)
        nu, foreign, own, power = (np.array(f.variables[v][:][near], float) for v in (
            "wavenumbers", "for_absco_ref", "self_absco_ref", "self_texp"))
    density = p_hpa / 1013.0 * 296.0 / T
    radiation = nu * np.tanh(C2 * nu / (2 * T))
    return (np.interp(NU_FINE, nu, foreign * density * radiation),
            np.interp(NU_FINE, nu, own * (296.0 / T) ** power * density * radiation))


def _table_for_layer(i):
    """Groups: 0 CO, 1 H2O (lines + foreign), 2 fixed gases + N2, 3 H2O self."""
    p = P_ALL[i]
    o3 = np.append(atm.O3_VMR, O3_TOP)[i]
    lines = {g: read_lines(g) for g in GASES}
    out = np.zeros((4, T_GRID.size, NU_FINE.size), "f4")
    for j, T in enumerate(T_GRID):
        k = {g: cross_section(g, p, T, lines[g]) for g in GASES}
        foreign, own = h2o_continuum(p, T)
        out[0, j] = 1e20 * k["CO"]
        out[1, j] = 1e20 * (k["H2O"] + foreign)
        out[2, j] = 1e20 * (CO2_2024 * k["CO2"] + N2O_2024 * k["N2O"] + o3 * k["O3"]
                            + n2_continuum(p, T))
        out[3, j] = 1e20 * own
    return out


class RealForward:
    """Forward model for one list of IASI channels (wavenumbers in cm-1)."""

    def __init__(self, channels):
        path = DATA / "xsec_table_real_v1.npy"
        if not path.exists():
            for gas in GASES:
                read_lines(gas)
            h2o_continuum(1000.0, 290.0)
            print("building the cross-section table for real data (once, minutes) ...")
            with ProcessPoolExecutor() as pool:
                np.save(path, np.stack(list(pool.map(_table_for_layer, range(N + 1))), axis=1))
        self.table = np.load(path)
        self.channels = np.asarray(channels, float)
        self.nu = NU_FINE
        self.ils = instrument_matrix(self.channels)

    def over(self, surface_pressure, sza=None):
        """The same model standing on ground at this pressure (hPa).
        sza: angle of the Sun from straight up, in degrees. Leave it out at night."""
        return Column(self, surface_pressure, sza)


def layer_air(surface_pressure):
    """Air per layer (molecules/cm2). Layers below the ground get nothing."""
    bottom = np.minimum(atm.P_EDGE[:-1], surface_pressure)
    bottom[0] = surface_pressure                       # lowest layer reaches the ground
    thickness = np.maximum(bottom - atm.P_EDGE[1:], 0.0)
    return atm.AIR / (atm.P_EDGE[:-1] - atm.P_EDGE[1:]) * thickness


class Column:
    """Has the same run() as ForwardModel, so oe.retrieve works on it unchanged."""

    def __init__(self, model, surface_pressure, sza=None):
        self.cos_sun = None if sza is None or sza >= 90 else np.cos(np.radians(sza))
        self.model = model
        self.channels = model.channels
        self.air = layer_air(surface_pressure)

    def run(self, ln_co, ln_h2o, T, Ts, secant, emissivity=EMISSIVITY, jacobian=False):
        T = np.append(T, min(T[-1] + 12.0, 235.0))     # rough mean temperature above 50 hPa
        co = np.append(np.exp(ln_co), CO_TOP)
        h2o = np.append(np.exp(ln_h2o), H2O_TOP)
        air = np.append(self.air, AIR_TOP) * secant * 1e-20

        table = self.model.table
        j = np.clip(np.searchsorted(T_GRID, T) - 1, 0, T_GRID.size - 2)
        w = ((T - T_GRID[j]) / 10.0).astype("f4")[:, None]
        i = np.arange(N + 1)
        lo, hi = table[:, i, j], table[:, i, j + 1]
        amount = np.stack([co * air, h2o * air, air, h2o ** 2 * air])[:, :, None].astype("f4")
        tau = ((1 - w) * lo + w * hi) * amount
        dtau_dT = ((hi - lo) / 10.0 * amount).sum(0)
        sun, sun_path = None, 1.0
        if self.cos_sun is not None:
            sun = planck(self.model.nu, SUN_T) * SUN_SOLID_ANGLE / np.pi * self.cos_sun
            sun_path = 1 / self.cos_sun / secant
        out = radiative_transfer(tau, dtau_dT, tau[0], tau[1] + 2 * tau[3], T, Ts, emissivity,
                                 self.model.ils, jacobian, sun, sun_path, self.model.nu)
        if not jacobian:
            return out
        y, K = out                                     # drop the fixed top layer from K
        n = N + 1
        keep = np.r_[0:N, n:n + N, 2 * n:2 * n + N, 3 * n]
        return y, K[:, keep]

    def co_column(self, ln_co):
        return np.exp(ln_co) @ self.air + CO_TOP * AIR_TOP

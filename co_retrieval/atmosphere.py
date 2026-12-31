"""Step 2. The atmosphere: a grid of layers and a generator of invented scenes.

IMPORTANT: scenes are SIMULATED. They are simple, plausible profiles, not
measurements and not output from a weather or chemistry model.
"""
from dataclasses import dataclass

import numpy as np

N_LAYERS = 20
P_EDGE = np.linspace(1000.0, 50.0, N_LAYERS + 1)      # hPa, surface first
P = 0.5 * (P_EDGE[1:] + P_EDGE[:-1])                  # mid-layer pressure, hPa
Z = -7.5 * np.log(P / 1000.0)                         # rough height, km
# Air molecules per cm2 in each layer: pressure thickness / (gravity x mass)
AIR = (P_EDGE[:-1] - P_EDGE[1:]) * 100 / 9.80665 / (0.028964 / 6.02214e23) / 1e4

# Gases held fixed in the retrieval (volume mixing ratios)
FIXED = {"CO2": 425e-6, "N2O": 338e-9}
O3_VMR = np.interp(-P, [-1000, -300, -100, -50], [40e-9, 70e-9, 300e-9, 1500e-9])

# --- What we believe about CO before looking at the spectrum (the prior) ---
CO_PRIOR = np.interp(-P, [-1000, -800, -400, -200, -50],
                     [130e-9, 110e-9, 95e-9, 80e-9, 40e-9])
CO_SIGMA = 0.35              # 1-sigma spread of ln(CO), about 35 %
CO_CORR_HPA = 400.0          # vertical correlation length (ULIRS found ~400 hPa)

T_SIGMA_FRAC = 0.01          # temperature known to 1 %   (as ULIRS)
H2O_SIGMA = 0.10             # water vapour known to 10 % (as ULIRS)
MET_CORR_KM = 3.0            # vertical correlation of those errors (as ULIRS)
TS_SIGMA = 5.0               # surface temperature prior error, K (as ULIRS)


def correlation(x, length):
    return np.exp(-np.abs(x[:, None] - x[None, :]) / length)


S_CO = CO_SIGMA ** 2 * correlation(P, CO_CORR_HPA)
S_H2O = H2O_SIGMA ** 2 * correlation(Z, MET_CORR_KM)


@dataclass
class Scene:
    """One sounding. `*_met` is what a weather forecast would have told us."""
    ln_co: np.ndarray
    ln_h2o: np.ndarray
    T: np.ndarray
    Ts: float
    emissivity: float
    secant: float            # 1/cos(viewing angle)
    ln_h2o_met: np.ndarray
    T_met: np.ndarray
    Ts_met: float


def saturation_vmr(T, p_hpa):
    es = 6.112 * np.exp(17.67 * (T - 273.15) / (T - 29.65))
    return es / p_hpa


def make_scene(rng):
    """Draw one random night-time, cloud-free scene."""
    T_air = rng.uniform(275, 303)                       # air temperature at the ground
    tropopause = np.interp(T_air, [275, 303], [10, 15.5]) + rng.normal(0, 0.7)
    lapse = rng.uniform(5.8, 6.9)
    T = T_air - lapse * np.minimum(Z, tropopause)
    T = np.maximum(T, 195.0)
    rh = np.clip(np.interp(Z, [0, 3, 10, 20], [0.75, 0.5, 0.35, 0.02])
                 * np.exp(rng.normal(0, 0.4)), 0.01, 1.0)
    h2o = np.maximum(rh * saturation_vmr(T, P), 4e-6)
    Ts = T_air + rng.normal(0, 4)                       # thermal contrast

    # The "forecast" is the truth plus an error of the size we assume in S_a.
    ST = temperature_covariance(T)
    draw = rng.multivariate_normal
    return Scene(
        ln_co=draw(np.log(CO_PRIOR), S_CO), ln_h2o=np.log(h2o), T=T, Ts=Ts,
        emissivity=rng.uniform(0.96, 1.0),
        secant=1 / np.cos(np.radians(rng.uniform(0, 30))),
        ln_h2o_met=np.log(h2o) + draw(np.zeros(N_LAYERS), S_H2O),
        T_met=T + draw(np.zeros(N_LAYERS), ST), Ts_met=Ts + rng.normal(0, TS_SIGMA))


def temperature_covariance(T):
    s = T_SIGMA_FRAC * T
    return np.outer(s, s) * correlation(Z, MET_CORR_KM)


def add_fire_plume(scene, factor=6.0, top_hpa=700.0):
    """Multiply CO by `factor` near the ground, fading out above `top_hpa`."""
    from dataclasses import replace
    shape = 1 / (1 + np.exp((top_hpa - P) / 40.0))
    return replace(scene, ln_co=scene.ln_co + np.log(factor) * shape)


def co_column(ln_co):
    """Total CO column of the modelled layers, molecules per cm2."""
    return np.exp(ln_co) @ AIR

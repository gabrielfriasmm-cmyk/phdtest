"""Step 1. How strongly does each gas absorb at each wavenumber?

Reads HITRAN2020 line parameters and turns them into absorption
cross-sections (cm2 per molecule), stored in a look-up table so that the
forward model never has to add up spectral lines again.
"""
import pathlib
import urllib.request

import numpy as np
from scipy.special import wofz

DATA = pathlib.Path(__file__).resolve().parent.parent / "data"

# HITRAN2020 lines, as repackaged by the MARFA project (pinned to one commit).
URL = ("https://raw.githubusercontent.com/Razumovskyy/MARFA/"
       "e13feced385ce0df86685baf60d97350811222f3/data/databases/HITRAN2020.{:02d}")
LINE = np.dtype([("nu", "f8"), ("S", "f4"), ("gamma_air", "f4"), ("gamma_self", "f4"),
                 ("E_low", "f4"), ("n_air", "f4"), ("iso", "i4"), ("shift", "f4")])

# HITRAN number, molar mass (g/mol), exponent of the rotational partition
# function, and vibrational modes as (wavenumber in cm-1, degeneracy).
GASES = {
    "H2O": (1, 18.0, 1.5, [(3657, 1), (1595, 1), (3756, 1)]),
    "CO2": (2, 44.0, 1.0, [(1333, 1), (667, 2), (2349, 1)]),
    "O3": (3, 48.0, 1.5, [(1103, 1), (701, 1), (1042, 1)]),
    "N2O": (4, 44.0, 1.0, [(1285, 1), (589, 2), (2224, 1)]),
    "CO": (5, 28.0, 1.0, [(2143, 1)]),
}
C2 = 1.438777      # second radiation constant, cm K
T_REF = 296.0      # HITRAN reference temperature, K

NU_FINE = np.arange(2141.0, 2183.5, 0.0025)   # fine grid that resolves the lines, cm-1
CUTOFF = 25.0                                 # each line is followed this far, cm-1


def read_lines(gas, margin=CUTOFF):
    """Return the HITRAN lines that can affect our window (downloads once)."""
    DATA.mkdir(exist_ok=True)
    path = DATA / f"HITRAN2020.{GASES[gas][0]:02d}"
    if not path.exists():
        print(f"downloading HITRAN2020 lines for {gas} ...")
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(URL.format(GASES[gas][0]), tmp)
        tmp.rename(path)
    lines = np.fromfile(path, LINE)
    near = (lines["nu"] > NU_FINE[0] - margin) & (lines["nu"] < NU_FINE[-1] + margin)
    lines = lines[near]
    # Lines a million times weaker than the strongest one do not matter here.
    return lines[lines["S"] > 1e-6 * lines["S"].max()]


def partition_ratio(gas, T):
    """Q(296 K) / Q(T): how the molecules spread over their energy levels."""
    _, _, power, modes = GASES[gas]

    def Q(t):
        q = t ** power
        for freq, degeneracy in modes:
            q /= (1 - np.exp(-C2 * freq / t)) ** degeneracy
        return q
    return Q(T_REF) / Q(T)


def cross_section(gas, p_hpa, T, lines=None):
    """Absorption cross-section on NU_FINE at one pressure and temperature."""
    lines = read_lines(gas) if lines is None else lines
    mass = GASES[gas][1]
    p_atm = p_hpa / 1013.25

    # Line strength at temperature T (HITRAN formula)
    S = (lines["S"] * partition_ratio(gas, T)
         * np.exp(-C2 * lines["E_low"] * (1 / T - 1 / T_REF))
         * (1 - np.exp(-C2 * lines["nu"] / T)) / (1 - np.exp(-C2 * lines["nu"] / T_REF)))
    # Pressure broadening (Lorentz half width) and thermal broadening (Doppler)
    lorentz = lines["gamma_air"] * p_atm * (T_REF / T) ** lines["n_air"]
    sigma = lines["nu"] * 3.0415e-7 * np.sqrt(T / mass)   # Doppler standard deviation
    centre = lines["nu"] + lines["shift"] * p_atm

    k = np.zeros(NU_FINE.size)
    for s, lw, sd, c in zip(S, lorentz, sigma, centre):
        i, j = np.searchsorted(NU_FINE, [c - CUTOFF, c + CUTOFF])
        d = NU_FINE[i:j] - c
        # Far from the centre a Voigt line is a pure Lorentz line, which is cheap.
        k[i:j] += s * lw / np.pi / (d * d + lw * lw)
        a, b = np.searchsorted(NU_FINE, [c - 0.25, c + 0.25])
        if b > a:
            d = NU_FINE[a:b] - c
            voigt = wofz((d + 1j * lw) / (sd * np.sqrt(2))).real / (sd * np.sqrt(2 * np.pi))
            k[a:b] += s * (voigt - lw / np.pi / (d * d + lw * lw))
    return k

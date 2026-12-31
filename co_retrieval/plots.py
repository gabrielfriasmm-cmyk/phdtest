"""Figures for the tutorial. Nothing scientific happens here."""
import matplotlib.pyplot as plt
import numpy as np

from . import atmosphere as atm
from .forward import CHANNELS, brightness_temperature
from .oe import CO

BLUE, ORANGE, AQUA, INK, GREY = "#257de0", "#f47230", "#00b894", "#191919", "#666666"
plt.rcParams.update({
    "figure.dpi": 110, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#bbbbbb", "axes.labelcolor": GREY, "xtick.color": GREY,
    "ytick.color": GREY, "axes.titlesize": 11, "axes.titlelocation": "left",
    "axes.grid": True, "grid.color": "#eeeeee", "axes.axisbelow": True,
    "legend.frameon": False, "lines.linewidth": 2})


def _pressure_axis(ax):
    ax.set_ylim(1000, 50)
    ax.set_ylabel("Pressure (hPa)")


def spectrum(y_all, y_no_co):
    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.plot(CHANNELS, brightness_temperature(y_no_co), color=ORANGE, label="Without CO")
    ax.plot(CHANNELS, brightness_temperature(y_all), color=BLUE, label="With CO")
    ax.set(xlabel="Wavenumber (cm$^{-1}$)", ylabel="Brightness temperature (K)",
           title="Simulated IASI-like spectrum: the gap between the curves is the CO signal")
    ax.legend(ncol=2, loc="lower left", bbox_to_anchor=(0, -0.42))
    return fig


def jacobian(K):
    fig, ax = plt.subplots(figsize=(9, 3.6))
    k = K[:, CO].T / (2.0e-5)
    m = np.abs(k).max()
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("d", [BLUE, "#efefef", ORANGE])
    im = ax.pcolormesh(CHANNELS, atm.P, k, cmap=cmap, vmin=-m, vmax=m, shading="nearest")
    ax.grid(False)
    _pressure_axis(ax)
    ax.set(xlabel="Wavenumber (cm$^{-1}$)", title="CO Jacobian: where in the atmosphere "
           "each channel feels CO")
    fig.colorbar(im, label="Change in signal / noise\nper unit ln(CO)")
    return fig


def one_retrieval(scene, res):
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 4.2))
    x, sd = res.x[CO], np.sqrt(np.diag(res.S_hat)[CO])
    a.fill_betweenx(atm.P, 1e9 * np.exp(x - sd), 1e9 * np.exp(x + sd), color=BLUE, alpha=0.18,
                    lw=0)
    a.plot(1e9 * atm.CO_PRIOR, atm.P, color=GREY, ls="--", label="Prior")
    a.plot(1e9 * np.exp(scene.ln_co), atm.P, color=ORANGE, label="Truth")
    a.plot(1e9 * np.exp(x), atm.P, color=BLUE, label="Retrieved (band: 1 sigma)")
    _pressure_axis(a)
    a.set(xlabel="CO (ppb)", title="Retrieved profile")
    a.legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3,
             columnspacing=1, handlelength=1.5)
    A = res.A[CO, CO]
    for i, colour in ((1, BLUE), (9, ORANGE), (16, AQUA)):
        b.plot(A[i], atm.P, color=colour, label=f"Row for {atm.P[i]:.0f} hPa")
        b.plot(0, atm.P[i], "o", color=colour, ms=8, mec="white")
    _pressure_axis(b)
    b.set(xlabel="Averaging kernel", title=f"Where the answer really comes from (DOFS {res.dofs:.1f})")
    b.legend(fontsize=9)
    fig.tight_layout()
    return fig


def agreement(reference, sigma, methods):
    """How far each method lands from fully converged OE, in error bars."""
    fig, axes = plt.subplots(1, len(methods), figsize=(9, 3.6), sharex=True, sharey=True)
    lo, hi = reference.min() / 1e18, reference.max() / 1e18
    for ax, (name, col) in zip(axes, methods.items()):
        ax.plot([lo, hi], [lo, hi], color="#bbbbbb", lw=1)
        ax.plot(reference / 1e18, col / 1e18, "o", ms=4, color=BLUE, alpha=0.5, mew=0)
        gap = np.median(np.abs(col - reference) / sigma)
        ax.set(title=f"{name}\ntypical gap: {gap:.2f} error bars",
               xlabel="Full OE column (10$^{18}$ cm$^{-2}$)")
    axes[0].set_ylabel("Column (10$^{18}$ cm$^{-2}$)")
    fig.tight_layout()
    return fig


def plumes(factors, bias):
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    for (name, b), colour in zip(bias.items(), (ORANGE, BLUE, AQUA)):
        ax.plot(factors, b, marker="o", color=colour, label=name, ms=8, mec="white",
                ls="--" if colour == AQUA else "-")
    ax.axhline(0, color="#bbbbbb", lw=1)
    ax.set(xlabel="Plume strength (CO near the ground multiplied by ...)",
           ylabel="Mean error in total column (%)", xticks=factors,
           title="Strong fire plumes: every method reads too low")
    ax.legend(loc="lower left", fontsize=9)
    return fig

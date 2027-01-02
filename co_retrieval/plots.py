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


# ---------- figures for the real-data notebook ----------
def real_fit(nu, measured, prior_fit, final_fit, noise):
    fig, (a, b) = plt.subplots(2, 1, figsize=(9, 5), sharex=True, height_ratios=[2, 1])
    for y, colour, name, marker in ((measured, INK, "Measured by IASI", "o"),
                                    (prior_fit, ORANGE, "Model, before the retrieval", None),
                                    (final_fit, BLUE, "Model, after the retrieval", None)):
        a.plot(nu, brightness_temperature(y, nu), color=colour, label=name, marker=marker, ms=6,
               ls="none" if marker else "-", zorder=3 if marker else 2)
    a.set(ylabel="Brightness temperature (K)", title="One real spectrum over the fire region")
    a.legend(fontsize=9)
    b.axhspan(-1, 1, color="#eeeeee")
    b.plot(nu, (measured - prior_fit) / noise, color=ORANGE)
    b.plot(nu, (measured - final_fit) / noise, color=BLUE)
    b.set(xlabel="Wavenumber (cm$^{-1}$)", ylabel="Measured - model\n(noise units)")
    fig.tight_layout()
    return fig


def against_tropomi(tropomi, columns, land):
    fig, ax = plt.subplots(figsize=(6, 5))
    for mask, colour, name in ((land > 0.95, ORANGE, "Land"), (land < 0.05, BLUE, "Sea")):
        ax.plot(tropomi[mask] / 1e18, columns[mask] / 1e18, "o", ms=4, alpha=0.5, mew=0,
                color=colour, label=name)
    top = np.nanpercentile(tropomi, 99.5) / 1e18
    ax.plot([1, top], [1, top], color="#999999", lw=1)
    ax.text(top * 0.72, top * 0.78, "equal", color=GREY)
    ax.set(xlabel="TROPOMI CO column (10$^{18}$ cm$^{-2}$)", xlim=(1, top), ylim=(1, top),
           ylabel="Our IASI hybrid column (10$^{18}$ cm$^{-2}$)",
           title="Good over the sea, too low over the fires")
    ax.legend(loc="upper left", markerscale=2)
    return fig


def maps(lat, lon, land, tropomi, columns):
    from matplotlib.colors import LinearSegmentedColormap
    ramp = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#6aabf1", "#2370cd", "#0e3d7e"])
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.6), sharex=True, sharey=True,
                             layout="constrained")
    for ax, c, name in zip(axes, (tropomi, columns), ("TROPOMI, afternoon", "Our hybrid on IASI, that night")):
        im = ax.scatter(lon, lat, c=c / 1e18, s=9, cmap=ramp, vmin=1.5, vmax=6, lw=0)
        ax.tricontour(lon, lat, land, levels=[0.5], colors="#999999", linewidths=0.8)
        ax.set(title=name, xlabel="Longitude", aspect="equal")
    axes[0].set_ylabel("Latitude")
    fig.colorbar(im, ax=axes, label="CO column (10$^{18}$ cm$^{-2}$)", extend="both", shrink=0.8)
    return fig


# ---------- figures for the improvement notebook ----------
def two_priors(smoke_mean, smoke_cov, normal_cov):
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for mean, cov, colour, name in ((np.log(atm.CO_PRIOR), normal_cov, BLUE, "Normal air"),
                                    (smoke_mean, smoke_cov, ORANGE, "Smoke")):
        sd = np.sqrt(np.diag(cov))
        ax.fill_betweenx(atm.P, 1e9 * np.exp(mean - sd), 1e9 * np.exp(mean + sd), color=colour,
                         alpha=0.18, lw=0)
        ax.plot(1e9 * np.exp(mean), atm.P, color=colour, label=name)
    _pressure_axis(ax)
    ax.set(xlabel="CO (ppb)", title="Two beliefs before looking (bands: 1 sigma)")
    ax.legend()
    return fig


def by_strength(edges, tropomi, methods):
    """Median ratio to TROPOMI, in bins of TROPOMI column."""
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    for (name, c), colour in zip(methods.items(), (GREY, BLUE, ORANGE)):
        x, r = [], []
        for a, b in zip(edges, edges[1:]):
            k = (tropomi >= a) & (tropomi < b) & np.isfinite(c)
            if k.sum() >= 15:
                x.append(np.median(tropomi[k]) / 1e18)
                r.append(np.median(c[k] / tropomi[k]))
        ax.plot(x, r, color=colour, marker="o", ms=8, mec="white", label=name)
    ax.axhline(1, color="#bbbbbb", lw=1)
    ax.set(xlabel="TROPOMI CO column (10$^{18}$ cm$^{-2}$)", ylabel="Column / TROPOMI",
           ylim=(0.4, 1.15))
    ax.legend(loc="lower left", fontsize=9)
    return fig


def day_and_night(sensitivity):
    """How much of extra CO in each layer shows up in the retrieved column.
    sensitivity: {label: array with one value per layer}"""
    fig, ax = plt.subplots(figsize=(5.6, 4))
    for (name, a), color in zip(sensitivity.items(), (ORANGE, BLUE)):
        ax.plot(a, atm.P, color=color, marker="o", ms=4, label=name)
    ax.axvline(1, color="#999999", lw=1, ls="--")
    ax.axvline(0, color="#999999", lw=1)
    _pressure_axis(ax)
    ax.set(xlabel="Share of extra CO that the retrieval reports",
           title="Smoke scenes: 1 is perfect, 0 is blind")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.15), ncol=2)
    return fig


def causes(labels, sizes):
    """sizes: {scene type: size of each cause in per cent of the column}"""
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    y = np.arange(len(labels))[::-1]
    for k, ((name, v), color) in enumerate(zip(sizes.items(), (BLUE, ORANGE))):
        at = y + 0.19 - 0.38 * k
        ax.barh(at, v, 0.34, color=color, label=name)
        for a, q in zip(at, v):
            ax.text(q + 0.25, a, f"{q:.1f}", va="center", fontsize=8, color=GREY)
    ax.set_yticks(y, labels)
    ax.grid(axis="y", visible=False)
    ax.set(xlabel="Typical effect on the CO column (%)", title="What each cause does to the answer")
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


def chosen_wavenumbers(nu, fine, chosen, weights, channel):
    """One channel: the fine spectrum under it, and the few points that stand for it."""
    near = np.abs(nu - channel) < 1.0
    picked = chosen[weights > 0]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.plot(nu[near], 1e3 * fine[near], color=BLUE, lw=1, label=f"All {near.sum()} fine points")
    size = 20 + 300 * weights[weights > 0]
    ax.scatter(nu[picked], 1e3 * fine[picked], s=size, color=ORANGE, zorder=3, edgecolor="white",
               label=f"The {picked.size} chosen ones (bigger = more weight)")
    ax.set(xlabel="Wavenumber (cm$^{-1}$)", ylabel="Radiance (mW)",
           title=f"Channel {channel:.2f} cm$^{{-1}}$ before the instrument blurs it")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.2), ncol=2)
    return fig


def against_contrast(centres, groups):
    """groups: {label: median column / TROPOMI per bin, NaN where there are too few}"""
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.axhline(1, color="#999999", lw=1, ls="--")
    ax.axvline(0, color="#999999", lw=1)
    for (name, v), color in zip(groups.items(), (BLUE, ORANGE)):
        ok = np.isfinite(v)
        ax.plot(np.asarray(centres)[ok], np.asarray(v)[ok], color=color, marker="o", label=name)
    ax.set(xlabel="Ground minus lowest air (K)", ylabel="Our column / TROPOMI", ylim=(0.4, 1.15),
           title="Heavy smoke: the warmer the ground, the better the answer")
    ax.legend(loc="lower right")
    return fig


def channel_ranking(channels, score, special):
    """One bar per channel. special: {channel: name}"""
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    x = np.arange(len(channels))
    marked = np.isin(channels, list(special))
    ax.bar(x[~marked], score[~marked], color="#c4ccd6", width=0.7)
    ax.bar(x[marked], score[marked], color=ORANGE, width=0.7)
    for c, name in special.items():
        i = int(np.where(channels == c)[0][0])
        ax.text(i, max(score[i], 0) + 0.01, name, ha="center", fontsize=9, color=INK)
    ax.axhline(0, color="#999999", lw=1)
    ax.set_xticks(x[::6], [f"{c:.0f}" for c in channels[::6]])
    ax.grid(axis="x", visible=False)
    ax.set(xlabel="Channel (cm$^{-1}$)", ylabel="Correlation with CO in smoke",
           title="Extra absorption that grows with smoke, channel by channel")
    return fig

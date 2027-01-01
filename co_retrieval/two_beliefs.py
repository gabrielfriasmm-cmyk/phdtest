"""Optimal estimation with TWO priors: "normal air" and "smoke".

One prior cannot serve both. A tight one pulls smoke back to normal; a loose one makes
every clean scene noisier. So we state both beliefs, say how likely each one is before
looking, and let Bayes' rule decide how much the spectrum supports each.

The spectrum is still used only once: the weights come from the same formula
(the "evidence") that gives optimal estimation its answer.
"""
from dataclasses import dataclass

import numpy as np

from . import atmosphere as atm
from .forward import C2, NOISE
from .oe import CO, Result, prior, run_model

P_SMOKE = 0.05                                     # how common smoke is, before looking
# Smoke: CO near the ground is raised by this factor on average, fading out with height
SMOKE_FACTOR, SMOKE_TOP_HPA = 2.5, 500.0
SMOKE_SIGMA = 0.7

# Dry sand does not glow equally at all wavenumbers. We allow the surface emissivity to
# tilt across the window: 1-sigma change of 0.015 from the middle to either end.
TILT_SIGMA = 0.015


def smoke_prior():
    """Mean and covariance of ln(CO) when there is smoke."""
    fade = 1 / (1 + np.exp((SMOKE_TOP_HPA - atm.P) / 60.0))
    mean = np.log(atm.CO_PRIOR) + np.log(SMOKE_FACTOR) * fade
    sigma = 0.3 + (SMOKE_SIGMA - 0.3) * fade
    return mean, np.outer(sigma, sigma) * atm.correlation(atm.P, atm.CO_CORR_HPA)


@dataclass
class TwoBeliefResult(Result):
    p_smoke: float = 0.0             # probability of smoke AFTER seeing the spectrum
    route: str = "full"
    tilt: np.ndarray = None          # fitted effect of the emissivity tilt on the spectrum


def beliefs(scene):
    """[(prior mean, prior covariance, probability), ...]"""
    x_a, S_a = prior(scene)
    x_s, S_s = x_a.copy(), S_a.copy()
    x_s[CO], S_s[CO, CO] = smoke_prior()
    return [(x_a, S_a, 1 - P_SMOKE), (x_s, S_s, P_SMOKE)]


def tilt_signal(nu, K, Ts):
    """Spectrum change for a 1-sigma emissivity tilt.

    K[:, -1] is the response to surface temperature. Dividing by dB/dT and multiplying
    by B turns it into the response to emissivity (B / (dB/dT) is written out below)."""
    u = C2 * nu / Ts
    b_over_db = Ts / u * (1 - np.exp(-u))
    position = (nu - nu.mean()) / (np.ptp(nu) / 2)
    return TILT_SIGMA * position * K[:, -1] * b_over_db


def blend_step(y, f, K, x, options, tilt, noise=NOISE):
    """One optimal-estimation step for each belief, then the weighted average."""
    target = y - f + K @ x                                     # the linearised measurement
    S_e = np.eye(y.size) * noise ** 2 + np.outer(tilt, tilt)   # noise + unknown tilt
    parts = []
    for x_a, S_a, p in options:
        M = K @ S_a @ K.T + S_e                                # spread of spectra we expect
        surprise = target - K @ x_a
        G = np.linalg.solve(M, K @ S_a).T                      # gain matrix
        M_inv_surprise = np.linalg.solve(M, surprise)
        log_w = np.log(p) - 0.5 * (surprise @ M_inv_surprise + np.linalg.slogdet(M)[1])
        parts.append((log_w, x_a + G @ surprise, S_a - G @ K @ S_a, G @ K,
                      tilt * (tilt @ M_inv_surprise)))
    log_w = np.array([q[0] for q in parts])
    w = np.exp(log_w - log_w.max())
    w /= w.sum()
    mean = sum(wi * q[1] for wi, q in zip(w, parts))
    S_hat = sum(wi * (q[2] + np.outer(q[1] - mean, q[1] - mean)) for wi, q in zip(w, parts))
    A = sum(wi * q[3] for wi, q in zip(w, parts))
    return mean, S_hat, A, w, sum(wi * q[4] for wi, q in zip(w, parts))


def retrieve_two(model, y, scene, x_start=None, max_iter=12, tol=0.1, noise=NOISE):
    options = beliefs(scene)
    x, converged = (options[0][0] if x_start is None else x_start), False
    for it in range(1, max_iter + 1):
        f, K = run_model(model, x, scene.secant)
        tilt = tilt_signal(model.channels, K, x[-1])
        new, S_hat, A, w, fitted_tilt = blend_step(y, f, K, x, options, tilt, noise)
        step, x = new - x, new
        leftover = y - f - K @ step - fitted_tilt
        # Compare the step with the error bars, in CO and in the fitted spectrum
        if (step[CO] @ np.linalg.solve(S_hat[CO, CO], step[CO]) < tol
                and np.mean((K @ step / noise) ** 2) < tol):
            converged = True
            break
    return TwoBeliefResult(x, S_hat, A, float(np.mean((leftover / noise) ** 2)), it, converged,
                           float(w[1]), tilt=fitted_tilt)


def draw_ln_co(rng, normal_cov, p_smoke=0.3):
    """Invented CO for training. Smoke is drawn more often than it really occurs,
    so that the network gets enough practice with it."""
    if rng.random() < p_smoke:
        return rng.multivariate_normal(*smoke_prior())
    return rng.multivariate_normal(np.log(atm.CO_PRIOR), normal_cov)


def hybrid_two(model, y, scene, x_guess, familiar=True, limit=0.03):
    """Network guess -> one blended physics step -> check -> accept or iterate.

    Both beliefs share one forward-model run, so the smoke option is almost free."""
    one = retrieve_two(model, y, scene, x_start=x_guess, max_iter=1)
    f = run_model(model, one.x, scene.secant, jacobian=False)
    real_chi2 = float(np.mean((y - f - one.tilt) ** 2) / NOISE ** 2)
    if familiar and abs(real_chi2 - one.chi2) < limit:
        one.chi2, one.converged, one.route = real_chi2, True, "fast"
        return one
    full = retrieve_two(model, y, scene, x_start=one.x)
    full.iterations, full.route = full.iterations + 1, "full"
    return full

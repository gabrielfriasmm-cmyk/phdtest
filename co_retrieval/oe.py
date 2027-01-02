"""Step 4. Optimal estimation (OE): the physics-based retrieval.

Finds the state x that best balances two things:
  * the simulated spectrum F(x) should match the measured one y (noise S_e)
  * x should not stray unreasonably far from the prior x_a (spread S_a)
Notation follows Rodgers (2000), Inverse Methods for Atmospheric Sounding.
"""
from dataclasses import dataclass

import numpy as np

from . import atmosphere as atm
from .forward import NOISE

N = atm.N_LAYERS
CO, H2O, TEMP, TS = slice(0, N), slice(N, 2 * N), slice(2 * N, 3 * N), 3 * N
N_STATE = 3 * N + 1


@dataclass
class Result:
    x: np.ndarray             # retrieved state
    S_hat: np.ndarray         # its error covariance
    A: np.ndarray             # averaging kernel
    chi2: float               # misfit per channel; about 1 for a good fit
    iterations: int           # forward-model + Jacobian evaluations used
    converged: bool

    @property
    def column(self):
        return atm.co_column(self.x[CO])

    air = None                       # air per layer, when the ground is not at 1000 hPa

    @property
    def column_error(self):
        g = np.exp(self.x[CO]) * (atm.AIR if self.air is None else self.air)              # d(column)/d(ln CO)
        return float(np.sqrt(g @ self.S_hat[CO, CO] @ g))

    @property
    def dofs(self):
        """Independent pieces of information on the CO profile."""
        return float(np.trace(self.A[CO, CO]))


def prior(scene):
    """Prior state and covariance. CO: fixed climatology. The rest: the forecast."""
    x_a = np.concatenate([np.log(atm.CO_PRIOR), scene.ln_h2o_met, scene.T_met,
                          [scene.Ts_met]])
    S_a = np.zeros((N_STATE, N_STATE))
    S_a[CO, CO] = getattr(scene, "S_co", atm.S_CO)       # real scenes bring their own
    S_a[H2O, H2O] = atm.S_H2O
    S_a[TEMP, TEMP] = atm.temperature_covariance(scene.T_met)
    S_a[TS, TS] = atm.TS_SIGMA ** 2
    return x_a, S_a


def truth(scene):
    return np.concatenate([scene.ln_co, scene.ln_h2o, scene.T, [scene.Ts]])


def run_model(model, x, secant, jacobian=True):
    return model.run(x[CO], x[H2O], x[TEMP], x[TS], secant, jacobian=jacobian)


def retrieve(model, y, scene, x_start=None, max_iter=12, tol=0.1, noise=NOISE):
    """Levenberg-Marquardt optimal estimation.

    `x_start` is only where the search begins. The prior x_a is never changed,
    so a machine-learning start cannot smuggle extra information into the answer.
    `tol`: stop when the last step was tiny compared with the error bars
    (Rodgers eq. 5.29: step' S_hat^-1 step).
    `noise`: 1-sigma error of each channel (one number, or one per channel).
    """
    x_a, S_a = prior(scene)
    Sa_inv = np.linalg.inv(S_a)
    x = x_a.copy() if x_start is None else x_start.copy()
    gamma, best_cost, saved, converged = 0.0, np.inf, None, False

    for it in range(1, max_iter + 1):
        f, K = run_model(model, x, scene.secant)
        r = y - f
        cost = np.sum((r / noise) ** 2) + (x - x_a) @ Sa_inv @ (x - x_a)
        if cost > best_cost * 1.001:              # step made things worse: be more careful
            gamma = max(8 * gamma, 1.0)
            x_old, r, K = saved
        else:                                     # step helped: accept it
            gamma = gamma / 4 if gamma > 0.1 else 0.0
            best_cost, x_old, saved = cost, x, (x, r, K)
        KtSe = K.T / noise ** 2
        information = KtSe @ K + Sa_inv           # = S_hat^-1
        step = np.linalg.solve(information + gamma * Sa_inv,
                               KtSe @ r - Sa_inv @ (x_old - x_a))
        x = x_old + step
        if gamma == 0 and step @ information @ step < tol:
            converged = True
            break

    S_hat = np.linalg.inv(information)
    A = S_hat @ KtSe @ K
    leftover = r - K @ step                       # predicted misfit after the last step
    chi2 = float(np.mean((leftover / noise) ** 2))
    return Result(x, S_hat, A, chi2, it, converged)

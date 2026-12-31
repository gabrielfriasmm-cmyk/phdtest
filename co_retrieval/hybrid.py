"""Step 6. The hybrid: the network jumps, the physics corrects and checks.

    1. The network guesses the state from the spectrum          (almost free)
    2. One optimal-estimation step from that guess              (1 model run + Jacobian)
    3. Re-run the model: did the step do what was predicted?    (1 model run, no Jacobian)
       yes, and the spectrum looks familiar -> accept
       no  -> carry on with the full iterative retrieval

The prior x_a is the same as in plain OE. The network only chooses the start.
"""
from dataclasses import dataclass

import numpy as np

from .forward import NOISE
from .oe import Result, retrieve, run_model

MISMATCH_LIMIT = 0.1     # allowed gap between real and predicted misfit per channel


@dataclass
class HybridResult:
    result: Result
    route: str            # "fast" or "full"


def hybrid_retrieve(model, y, scene, x_guess, familiar=True):
    one = retrieve(model, y, scene, x_start=x_guess, max_iter=1)
    f = run_model(model, one.x, scene.secant, jacobian=False)
    real_chi2 = np.mean((y - f) ** 2) / NOISE ** 2
    if familiar and abs(real_chi2 - one.chi2) < MISMATCH_LIMIT:
        one.chi2, one.converged = float(real_chi2), True
        return HybridResult(one, "fast")
    full = retrieve(model, y, scene, x_start=one.x)
    full.iterations += 1
    return HybridResult(full, "full")

"""Step 5. The machine-learning part: from spectrum to state in one jump.

Training pairs come from the forward model, so the network learns to invert
*our* physics. It also inherits every simplification in that physics.
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from . import atmosphere as atm
from .forward import NOISE, ForwardModel
from .oe import CO, prior, truth

_model = None


def _simulate_block(args):
    global _model
    seed, n = args
    _model = _model or ForwardModel()
    rng = np.random.default_rng(seed)
    scenes = [atm.make_scene(rng) for _ in range(n)]
    return scenes, np.array([_model.observe(s, rng) for s in scenes])


def simulate(n, seed):
    """Make n random scenes and their noisy spectra, using all processor cores.

    Use a different seed for training and for testing, so that no test scene
    has been seen in training."""
    ForwardModel()                                     # build the table once if needed
    seeds = np.random.SeedSequence(seed).spawn(20)
    sizes = [len(c) for c in np.array_split(np.arange(n), 20)]
    with ProcessPoolExecutor() as pool:
        blocks = list(pool.map(_simulate_block, zip(seeds, sizes)))
    return [s for b in blocks for s in b[0]], np.vstack([b[1] for b in blocks])


def prior_scale(scene):
    x_a, S_a = prior(scene)
    return x_a, np.sqrt(np.diag(S_a))


class FirstGuess:
    """PCA compression + regression. kind = "network" or "linear"."""

    def __init__(self, n_pc=25, kind="network", hidden=(256, 256), seed=0):
        self.pca = PCA(n_pc, whiten=True, random_state=seed)
        self.scale_in = StandardScaler()
        if kind == "network":
            self.reg = MLPRegressor(hidden_layer_sizes=hidden, alpha=1.0, batch_size=256, learning_rate_init=1e-3,
                                    early_stopping=True, validation_fraction=0.1,
                                    n_iter_no_change=8, max_iter=200, random_state=seed)
        else:
            self.reg = Ridge(1.0)

    def _inputs(self, scenes, Y):
        """Compressed spectrum + viewing angle + the weather forecast."""
        extra = np.array([np.concatenate([[s.secant, s.Ts_met], s.T_met, s.ln_h2o_met])
                          for s in scenes])
        if hasattr(scenes[0], "ps"):                 # real terrain: surface pressure varies
            extra = np.column_stack([extra, [s.ps for s in scenes]])
        return np.hstack([self.pca.transform(Y / NOISE), extra])

    def fit(self, scenes, Y):
        self.pca.fit(Y / NOISE)
        X = self.scale_in.fit_transform(self._inputs(scenes, Y))
        # Target: how far the truth is from the prior, in units of prior sigma
        Z = []
        for s in scenes:
            x_a, sd = prior_scale(s)
            Z.append((truth(s) - x_a) / sd)
        self.reg.fit(X, np.array(Z))
        self.limit = np.quantile(self.unusual(Y), 0.999)
        return self

    def predict(self, scenes, Y):
        z = self.reg.predict(self.scale_in.transform(self._inputs(scenes, Y)))
        out = []
        for s, zi in zip(scenes, z):
            x_a, sd = prior_scale(s)
            out.append(x_a + sd * zi)
        return np.array(out)

    def unusual(self, Y):
        """How unlike the training spectra is this one? (two PCA checks, take the worst)"""
        Yn = Y / NOISE
        pc = self.pca.transform(Yn)
        far = np.mean(pc ** 2, axis=1)                                   # odd mixture
        lost = np.mean((Yn - self.pca.inverse_transform(pc)) ** 2, axis=1)   # odd shape
        return np.maximum(far, lost)


def columns(X):
    """Total CO column for each row of a state matrix."""
    return np.exp(np.asarray(X)[:, CO]) @ atm.AIR

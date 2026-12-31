"""Checks that the physics and the mathematics do what they claim."""
import numpy as np
import pytest

from co_retrieval import atmosphere as atm
from co_retrieval import oe
from co_retrieval.forward import CHANNELS, NOISE, ForwardModel, planck
from co_retrieval.hybrid import hybrid_retrieve
from co_retrieval.spectroscopy import read_lines


@pytest.fixture(scope="module")
def model():
    return ForwardModel()


@pytest.fixture(scope="module")
def cases(model):
    rng = np.random.default_rng(99)
    scenes = [atm.make_scene(rng) for _ in range(60)]
    return [(s, model.observe(s, rng)) for s in scenes]


def test_strongest_co_lines_are_where_they_should_be():
    lines = read_lines("CO")
    for nu, strength in ((2147.081, 9.48e-20), (2150.856, 1.865e-19), (2154.596, 2.70e-19)):
        i = np.argmin(np.abs(lines["nu"] - nu) + (lines["S"] < 1e-20))
        assert abs(lines["nu"][i] - nu) < 0.01
        assert lines["S"][i] == pytest.approx(strength, rel=0.02)


def test_isothermal_black_scene_gives_the_planck_curve(model):
    """If everything has one temperature, gases must become invisible."""
    n = atm.N_LAYERS
    y = model.run(np.log(atm.CO_PRIOR), np.full(n, np.log(1e-3)), np.full(n, 280.0), 280.0,
                  1.0, emissivity=1.0)
    assert np.allclose(y, planck(CHANNELS, 280.0), rtol=2e-3)


def test_jacobian_matches_finite_differences(model, cases):
    scene = cases[0][0]
    x = oe.truth(scene)
    _, K = oe.run_model(model, x, scene.secant)
    for i in (5, 10, 19, 22, 30, 41, 50, 60):
        h = 0.05 if i < 40 else 0.5
        d = np.zeros(x.size)
        d[i] = h
        fd = (oe.run_model(model, x + d, scene.secant, False)
              - oe.run_model(model, x - d, scene.secant, False)) / (2 * h)
        assert np.abs(fd - K[:, i]).max() < 0.03 * np.abs(K[:, i]).max()


def test_error_bars_are_honest(model, cases):
    """Actual errors divided by claimed errors should have a spread near 1."""
    z, chi2 = [], []
    for scene, y in cases:
        r = oe.retrieve(model, y, scene)
        assert r.converged and 0.8 < r.dofs < 2.2
        z.append((r.column - atm.co_column(scene.ln_co)) / r.column_error)
        chi2.append(r.chi2)
    assert 0.75 < np.std(z) < 1.3
    assert 0.85 < np.mean(chi2) < 1.05


def test_start_point_does_not_change_the_answer(model, cases):
    """A bad first guess may cost time but must not move the solution."""
    for scene, y in cases[:10]:
        ref = oe.retrieve(model, y, scene, tol=1e-3, max_iter=30)
        x_a, _ = oe.prior(scene)
        shifted = x_a.copy()
        shifted[oe.CO] += 0.4
        for method in (oe.retrieve(model, y, scene, shifted),
                       hybrid_retrieve(model, y, scene, shifted, familiar=False).result):
            assert abs(method.column - ref.column) < 0.1 * ref.column_error


def test_noise_level(model, cases):
    scene, y = cases[0]
    clean = model.run(scene.ln_co, scene.ln_h2o, scene.T, scene.Ts, scene.secant,
                      scene.emissivity)
    assert np.std(y - clean) == pytest.approx(NOISE, rel=0.25)

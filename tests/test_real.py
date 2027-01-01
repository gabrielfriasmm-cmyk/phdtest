"""Checks for the real-data forward model and the sample file."""
import numpy as np
import pytest

from co_retrieval import atmosphere as atm
from co_retrieval import oe, real_data
from co_retrieval.forward import planck
from co_retrieval.real_forward import AIR_TOP, RealForward, layer_air


@pytest.fixture(scope="module")
def setup():
    data, scenes = real_data.load()
    return data, scenes, RealForward(data["channels"])


@pytest.mark.parametrize("ps", [1013.0, 975.0, 720.0])
def test_air_adds_up_to_the_surface_pressure(ps):
    per_hpa = atm.AIR[0] / (atm.P_EDGE[0] - atm.P_EDGE[1])
    assert layer_air(ps).sum() + AIR_TOP == pytest.approx(per_hpa * ps, rel=1e-6)
    assert (layer_air(ps) >= 0).all()


def test_jacobian_matches_finite_differences(setup):
    data, scenes, model = setup
    s = scenes[0]
    here = model.over(s.ps)
    x, _ = oe.prior(s)
    _, K = oe.run_model(here, x, s.secant)
    for i in (3, 10, 19, 21, 24, 30, 45, 52, 60):       # 21 and 24 include self-continuum
        h = 0.05 if i < 40 else 0.5
        d = np.zeros(x.size)
        d[i] = h
        fd = (oe.run_model(here, x + d, s.secant, False)
              - oe.run_model(here, x - d, s.secant, False)) / (2 * h)
        assert np.abs(fd - K[:, i]).max() < 0.04 * np.abs(K[:, i]).max()


def test_more_self_continuum_means_a_colder_view(setup):
    """Extra water vapour hides the warm surface behind cooler air."""
    data, scenes, model = setup
    s = scenes[0]
    here = model.over(s.ps)
    y = here.run(np.log(atm.CO_PRIOR), s.ln_h2o_met, s.T_met, s.Ts_met + 5, s.secant)
    wet = here.run(np.log(atm.CO_PRIOR), s.ln_h2o_met + 0.5, s.T_met, s.Ts_met + 5, s.secant)
    assert (wet < y).mean() > 0.9
    assert (y < planck(data["channels"], s.Ts_met + 5)).all()


def test_real_spectra_are_fitted_to_the_noise(setup):
    data, scenes, model = setup
    chi2 = [oe.retrieve(model.over(s.ps), y, s).chi2
            for s, y in zip(scenes[::100], data["radiance"][::100])]
    assert np.mean(chi2) < 1.0

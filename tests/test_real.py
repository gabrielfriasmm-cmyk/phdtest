"""Checks for the real-data forward model and the sample file."""
import numpy as np
import pytest

from co_retrieval import atmosphere as atm
from co_retrieval import oe, real_data
from co_retrieval.forward import brightness_temperature, planck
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


def test_two_beliefs_tell_smoke_from_normal_air(setup):
    """On simulated scenes with known truth: spot smoke, and do no harm without it."""
    from co_retrieval import two_beliefs as tb
    data, scenes, model = setup
    rng = np.random.default_rng(3)
    p, gain = {"normal": [], "smoke": []}, []
    for s in scenes[:400:10]:
        here = model.over(s.ps)
        for kind in p:
            if kind == "smoke":
                ln_co = tb.smoke_prior()[0] + 0.5 * (atm.P > 500)
            else:
                ln_co = rng.multivariate_normal(np.log(atm.CO_PRIOR), real_data.S_CO_REAL)
            y = here.run(ln_co, s.ln_h2o_met, s.T_met, s.Ts_met, s.secant)
            y = y + rng.normal(0, 2e-5, y.size)
            r = tb.retrieve_two(here, y, s)
            assert r.converged
            p[kind].append(r.p_smoke)
            if kind == "smoke":
                true = here.co_column(ln_co)
                one = oe.retrieve(here, y, s)
                gain.append(abs(here.co_column(one.x[oe.CO]) - true)
                            - abs(here.co_column(r.x[oe.CO]) - true))
    assert np.mean(p["smoke"]) > 0.5 and np.mean(p["normal"]) < 0.1
    assert np.mean(gain) > 0


def test_emissivity_tilt_signal_matches_the_model(setup):
    from co_retrieval import two_beliefs as tb
    data, scenes, model = setup
    s = scenes[0]
    here = model.over(s.ps)
    x, _ = oe.prior(s)
    _, K = oe.run_model(here, x, s.secant)
    nu = here.channels
    position = (nu - nu.mean()) / (np.ptp(nu) / 2)
    up, down = (here.run(x[:20], x[20:40], x[40:60], x[60], s.secant, emissivity=e)
                for e in (0.985, 0.965))
    direct = (up - down) / 0.02 * tb.TILT_SIGMA * position
    assert np.allclose(tb.tilt_signal(nu, K, x[60]), direct, atol=0.25 * np.abs(direct).max())


def test_sunlight_is_reflected_and_its_jacobian_is_right(setup):
    data, scenes, model = setup
    s = scenes[0]
    x, _ = oe.prior(s)
    night, low, high = (oe.run_model(model.over(s.ps, a), x, s.secant, jacobian=False)
                        for a in (None, 70.0, 20.0))
    assert (low > night).all() and (high > low).all()
    assert (high - night).max() < 10 * 2e-5                  # a small term, a few times the noise
    here = model.over(s.ps, 40.0)
    _, K = oe.run_model(here, x, s.secant)
    for i in (5, 23, 45, 60):                                # CO, water, air and ground temperature
        e = np.zeros(x.size)
        e[i] = 0.05 if i < 40 else 0.5
        up, down = (oe.run_model(here, x + q, s.secant, jacobian=False) for q in (e, -e))
        slope = (up - down) / (2 * e[i])
        assert np.allclose(K[:, i], slope, atol=0.02 * np.abs(slope).max())


def test_mistakes_made_on_purpose_do_what_they_say(setup):
    from co_retrieval import error_budget as eb
    data, scenes, model = setup
    s = scenes[0]
    x, _ = oe.prior(s)
    run = lambda m: m.over(s.ps).run(*np.split(x[:-1], 3), x[-1], s.secant)
    y = run(model)
    assert np.allclose(run(eb.WrongModel(model)), y)
    for source in eb.SOURCES:
        if source.key != "offset":
            assert np.abs(run(eb.WrongModel(model, **{source.key: source.amount})) - y).max() > 0, source
    # Lines 3 % too strong need about 3 % less CO to give the same spectrum
    wrong = eb.WrongModel(model, strength=0.03).over(s.ps)
    same = wrong.run(x[:20] - np.log(1.03), *np.split(x[20:-1], 2), x[-1], s.secant)
    assert np.abs(same - y).max() < 0.1 * 2e-5
    warmer = brightness_temperature(eb.add_offset(model.channels, y, 0.2), model.channels)
    assert np.allclose(warmer - brightness_temperature(y, model.channels), 0.2, atol=0.01)


def test_quality_flag_stops_a_thick_cloud_and_passes_clear_sky(setup):
    from co_retrieval import error_budget as eb
    from co_retrieval.two_beliefs import retrieve_two
    data, scenes, model = setup
    some = scenes[:200:20]
    for cover, passes in ((0.0, True), (0.6, False)):
        results = []
        for s in some:
            y = model.over(s.ps).run(np.log(atm.CO_PRIOR), s.ln_h2o_met, s.T_met, s.Ts_met, s.secant)
            y = eb.add_cloud(model, y, s, cover, top_hpa=400.0)
            results.append(retrieve_two(model.over(s.ps), y, s))
        assert (real_data.trustworthy(some, results) == passes).all()


def test_fast_model_matches_the_full_one(setup):
    """Weather, angles and CO that were not used to choose the wavenumbers."""
    data, scenes, model = setup
    fast = real_data._model(data["channels"], fast=True)
    assert fast.nu.size < 500
    for s, sza in zip(scenes[::200], [None, 30.0] * 5):
        x, _ = oe.prior(s)
        x[:20] += np.log(2.0) * (atm.P > 600)
        y, K = oe.run_model(model.over(s.ps, sza), x, s.secant)
        y_fast, K_fast = oe.run_model(fast.over(s.ps, sza), x, s.secant)
        assert np.abs(y_fast - y).max() < 0.1 * 2e-5
        assert np.linalg.norm(K_fast[:, :20] - K[:, :20]) < 0.02 * np.linalg.norm(K[:, :20])


def test_ammonia_index_finds_ammonia_that_we_put_in():
    from co_retrieval import other_gases as og
    d = og.load()
    k = og.ammonia_fingerprint(d["channels"])
    assert d["channels"][np.argmax(k)] == 965.5
    learn, test, _ = og.split(d, "amazon 20240911 day")
    normal = og.usual(d["bt"][learn])
    before = og.index(d["bt"][test], normal, k)
    after = og.index(d["bt"][test] - 1.0 * k, normal, k)        # 1 K of extra absorption
    assert abs(np.median(before)) < 0.5
    assert np.median(after - before) > 2

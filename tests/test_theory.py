import math

import pytest

import tesim as ts


def test_params_validation():
    with pytest.raises(ValueError):
        ts.Params(u=1.5)
    with pytest.raises(ValueError):
        ts.Params(u=0.1, b=-0.01)


def test_tilted_poisson_is_poisson_for_linear_selection():
    # e^{-a k} pi_m(k) is proportional to pi_{m e^{-a}}(k)
    p = ts.Params(u=0.0, a=0.05)
    for m in [0.5, 3.0, 40.0]:
        assert ts.tilted_poisson_mean(m, p) == pytest.approx(m * math.exp(-0.05), rel=1e-10)


def test_tilted_poisson_without_selection_is_m():
    p = ts.Params(u=0.0)
    assert ts.tilted_poisson_mean(7.3, p) == pytest.approx(7.3, rel=1e-10)
    assert ts.tilted_poisson_mean(0.0, p) == 0.0


def test_no_equilibrium_without_synergy():
    assert ts.closure_equilibrium(ts.Params(u=0.02, v=0.001, a=0.01)) is None
    # transposition too weak to invade
    assert ts.closure_equilibrium(ts.Params(u=0.001, v=0.002, b=0.001)) is None
    # c e^{-a} > 1 but c e^{-a-b/2} < 1: a rare TE still cannot invade
    p = ts.Params(u=0.02, v=0.0, a=0.0, b=0.05)
    assert ts.growth_factor(p) > 1 > ts.growth_factor(p) * math.exp(-p.b / 2)
    assert ts.closure_equilibrium(p) is None


def test_closure_equilibrium_is_fixed_point():
    p = ts.Params(u=0.02, v=0.002, a=0.003, b=0.001)
    m = ts.closure_equilibrium(p)
    assert m is not None and m > 0
    assert ts.closure_map(m, p) == pytest.approx(m, rel=1e-8)


@pytest.mark.parametrize("u,v,a,b", [(0.02, 0.002, 0.0, 0.001), (0.01, 0.001, 0.002, 0.0005)])
def test_rule_of_thumb_close_to_closure(u, v, a, b):
    p = ts.Params(u=u, v=v, a=a, b=b)
    assert ts.equilibrium_rule_of_thumb(p) == pytest.approx(ts.closure_equilibrium(p), rel=0.03)


def test_neutral_expected_mean_requires_no_selection():
    with pytest.raises(ValueError):
        ts.neutral_expected_mean(5.0, ts.Params(u=0.1, b=0.01), 3)
    p = ts.Params(u=0.1, v=0.05)
    assert ts.neutral_expected_mean(5.0, p, 2) == pytest.approx(5.0 * (1.1 * 0.95) ** 2)

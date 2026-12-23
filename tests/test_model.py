"""Simulation against exact results; seeds fixed, tolerance about 4 standard errors."""

import numpy as np
import pytest

import tesim as ts


def rng(seed=0):
    return np.random.default_rng(seed)


def random_population(N, L, density, seed):
    """Population with heterogeneous copy numbers (site occupied w.p. density)."""
    return rng(seed).random((N, 2, L)) < density


def test_initial_population_counts():
    G = ts.initial_population(30, 200, 5, rng(1))
    assert G.shape == (30, 2, 200)
    assert np.all(G.sum(axis=2) == 5)


def test_gamete_mean_exact():
    # one parent, many gametes: E[copies] = (1+u)(1-v) n_parent / 2
    p = ts.Params(u=0.1, v=0.05)
    G = random_population(1, 500, 0.04, seed=2)
    n_parent = ts.copy_numbers(G)[0]
    m = 100_000
    g = ts.make_gametes(G, np.zeros(m, dtype=int), p, rng(3))
    k = g.sum(axis=1)
    target = ts.growth_factor(p) * n_parent / 2
    se = k.std(ddof=1) / np.sqrt(m)
    assert abs(k.mean() - target) <= 4 * se


def test_insertions_uniform_over_empty_sites():
    # identical homologs with copies at sites 0..9; u = 1: every copy makes one new copy
    L, m = 60, 40_000
    G = np.zeros((1, 2, L), bool)
    G[0, :, :10] = True
    g = ts.make_gametes(G, np.zeros(m, dtype=int), ts.Params(u=1.0), rng(4))
    assert np.all(g[:, :10])  # old copies kept (v = 0)
    assert np.all(g.sum(axis=1) == 20)  # exactly 10 new copies each
    counts = g[:, 10:].sum(axis=0)  # 50 empty sites, expected 40000*10/50 each
    expected = m * 10 / 50
    # each count is Bin(m, 1/5), so divide by (1 - 1/5); the 10 sites of a gamete are
    # distinct (sampling without replacement), which adds a factor 50/49; after both
    # corrections the statistic is approximately chi-square with 49 df: mean 49, sd ~ 9.9
    chi2 = ((counts - expected) ** 2 / expected).sum() / (1 - 10 / 50) * (49 / 50)
    assert chi2 < 49 + 4 * 9.9


def test_offspring_mean_exact_with_selection():
    p = ts.Params(u=0.05, v=0.01, a=0.02, b=0.004)
    G = random_population(150, 600, 0.02, seed=5)
    target = ts.expected_offspring_mean(ts.copy_numbers(G), p)
    r = rng(6)
    means = np.array([ts.copy_numbers(ts.step(G, p, r)).mean() for _ in range(1500)])
    se = means.std(ddof=1) / np.sqrt(means.size)
    assert abs(means.mean() - target) <= 4 * se
    # and selection matters: the neutral prediction is clearly different
    neutral = ts.growth_factor(p) * ts.copy_numbers(G).mean()
    assert abs(means.mean() - neutral) > 10 * se


def test_neutral_mean_over_generations():
    p = ts.Params(u=0.05, v=0.01)
    n0, T, reps = 6, 15, 300
    r = rng(7)
    finals = []
    for _ in range(reps):
        G = ts.initial_population(40, 1500, n0 // 2, r)
        _, tr = ts.simulate(G, p, T, r)
        finals.append(tr.mean[-1])
    finals = np.array(finals)
    target = ts.neutral_expected_mean(n0, p, T)
    se = finals.std(ddof=1) / np.sqrt(reps)
    assert abs(finals.mean() - target) <= 4 * se


def test_equilibrium_near_poisson_closure():
    # Approximate result, so only a sanity check: the closure assumes Poisson copy
    # numbers; in simulations they are a few percent over-dispersed, which lowers the
    # equilibrium by about 3 % on average (0-8 % over independent runs). A bug shifting
    # m* by less than a few percent would pass.
    p = ts.Params(u=0.02, v=0.002, b=0.001)
    G = ts.initial_population(400, 2000, 4, rng(8))
    _, tr = ts.simulate(G, p, 1200, rng(9))
    late = np.asarray(tr.mean[400:])
    assert late.mean() == pytest.approx(ts.closure_equilibrium(p), rel=0.10)


def test_out_of_sites_raises():
    G = np.ones((1, 2, 5), bool)
    G[0, :, 4] = False
    with pytest.raises(RuntimeError):
        ts.make_gametes(G, np.zeros(10, dtype=int), ts.Params(u=1.0), rng(10))


def test_reproducible():
    G = ts.initial_population(20, 100, 2, rng(11))
    a = ts.simulate(G, ts.Params(u=0.05, b=0.01), 5, rng(12))[1].mean
    b = ts.simulate(G, ts.Params(u=0.05, b=0.01), 5, rng(12))[1].mean
    assert a == b

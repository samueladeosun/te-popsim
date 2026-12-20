"""Exact identities and approximations for the TE model in :mod:`tesim.model`.

Notation: c = (1+u)(1-v) is the expected number of copies a copy leaves in one
gamete-generation, ignoring selection; w(n) = exp(-a n - b n^2/2).
"""

from __future__ import annotations

import math

import numpy as np

from .model import Params, log_fitness, selection_weights


def growth_factor(p: Params) -> float:
    """c = (1+u)(1-v)."""
    return (1 + p.u) * (1 - p.v)


def expected_offspring_mean(n: np.ndarray, p: Params) -> float:
    """Exact E[mean offspring copy number | current copy numbers n].

    A gamete from a parent with n_j copies carries n_j/2 copies on average (free
    recombination), keeps each with probability 1-v, and then each kept copy adds a
    new one with probability u: mean (1+u)(1-v) n_j / 2. Parents are chosen with
    probability w_j / sum w, two gametes per offspring. Hence
        E[n'] = (1+u)(1-v) * sum_j n_j w_j / sum_j w_j.
    """
    n = np.asarray(n, dtype=float)
    return growth_factor(p) * float(np.dot(selection_weights(n, p), n))


def neutral_expected_mean(n0: float, p: Params, t: int | np.ndarray) -> np.ndarray:
    """Without selection (a = b = 0): E[mean copy number at generation t] = c^t * n0.

    Follows from expected_offspring_mean by the tower property, since the conditional
    expectation is linear in the current mean.
    """
    if p.a != 0 or p.b != 0:
        raise ValueError("only valid without selection (a = b = 0)")
    return n0 * growth_factor(p) ** np.asarray(t, dtype=float)


def tilted_poisson_mean(m: float, p: Params) -> float:
    """Mean copy number of the selected parents if copy numbers are Poisson(m).

    sum_k k pi_m(k) w(k) / sum_k pi_m(k) w(k), computed in log space. For b = 0 this
    equals m * exp(-a) exactly (an exponentially tilted Poisson is Poisson).
    """
    if m <= 0:
        return 0.0
    K = int(m + 40 * math.sqrt(m) + 60)
    k = np.arange(K)
    logpi = k * math.log(m) - m - np.array([math.lgamma(x + 1) for x in k])
    lw = logpi + log_fitness(k, p)
    w = np.exp(lw - lw.max())
    return float(np.dot(k, w) / w.sum())


def closure_map(m: float, p: Params) -> float:
    """One generation of the 'Poisson closure': m -> c * tilted_poisson_mean(m)."""
    return growth_factor(p) * tilted_poisson_mean(m, p)


def closure_equilibrium(p: Params, m_max: float = 1e5, tol: float = 1e-10) -> float | None:
    """Positive fixed point m* of the Poisson closure, or None if there is none.

    For b > 0, tilted(m)/m decreases strictly in m, so a positive fixed point exists,
    and is unique, iff a rare TE grows: c * exp(-a - b/2) > 1 (the slope of the map
    at m = 0). Bisection then finds it. For b = 0 the closure is linear,
    m -> c e^{-a} m, and has no isolated positive equilibrium: the TE either grows
    without bound or disappears. This is the classic reason why synergistic selection
    (b > 0) is needed to contain a TE by selection alone.
    """
    c = growth_factor(p)
    if p.b == 0 or c * math.exp(-p.a) <= 1:
        return None
    f = lambda m: closure_map(m, p) - m
    lo, hi = 1e-9, 1.0
    if f(lo) <= 0:
        # rare TE does not grow: near m = 0 the map is ~ c e^{-a - b/2} m <= m
        return None
    while f(hi) > 0:
        hi *= 2
        if hi > m_max:
            raise RuntimeError(f"equilibrium exceeds m_max = {m_max}")
    while hi - lo > tol * max(1.0, hi):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
    return 0.5 * (lo + hi)


def equilibrium_rule_of_thumb(p: Params) -> float:
    """m* ~ (1 - 1/c - a)/b ~ (u - v - a)/b for small parameters.

    From the first-order selection approximation  n_sel ~ m - Var(n) (a + b m)  with
    Var(n) = m (Poisson) and the equilibrium condition c * n_sel = m.
    """
    if p.b == 0:
        raise ValueError("needs b > 0")
    return (1 - 1 / growth_factor(p) - p.a) / p.b

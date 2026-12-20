"""Individual-based simulation of transposable elements (TEs) in a diploid population.

Model (one generation, Wright-Fisher with selection), in the spirit of the classic
models of Charlesworth & Charlesworth (1983) and Langley, Brookfield & Kaplan (1983):

* A genome has two homologous chromosomes, each with L insertion sites; a site is
  either empty or carries one TE copy. ``n`` = number of copies in a diploid individual.
* Selection: an individual with n copies has fitness w(n) = exp(-a n - b n^2 / 2).
  b > 0 is *synergistic* selection (each extra copy hurts more than the last).
* Each of the N offspring is formed from two gametes. For each gamete a parent is
  drawn with probability proportional to fitness (independently for the two gametes).
* Gamete formation: free recombination (each site comes from either parental homolog
  with probability 1/2, independently), then each copy is excised with probability v,
  then each remaining copy transposes with probability u, inserting a new copy at a
  uniformly chosen empty site of the same gamete.

Exact consequence (see theory.py): given the current population,
    E[mean copy number of offspring] = (1+u)(1-v) * sum_j n_j w_j / sum_j w_j,
as long as gametes never run out of empty sites.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Params:
    """Model parameters (rates per copy per generation)."""

    u: float  # transposition probability
    v: float = 0.0  # excision probability
    a: float = 0.0  # linear selection coefficient
    b: float = 0.0  # synergistic (quadratic) selection coefficient

    def __post_init__(self):
        if not (0 <= self.u <= 1 and 0 <= self.v <= 1):
            raise ValueError("need 0 <= u, v <= 1")
        if self.a < 0 or self.b < 0:
            raise ValueError("need a, b >= 0 (TEs are neutral or harmful)")


def copy_numbers(G: np.ndarray) -> np.ndarray:
    """Copies per diploid individual; G has shape (N, 2, L), dtype bool."""
    return G.sum(axis=(1, 2))


def log_fitness(n: np.ndarray, p: Params) -> np.ndarray:
    n = np.asarray(n, dtype=float)
    return -p.a * n - 0.5 * p.b * n**2


def selection_weights(n: np.ndarray, p: Params) -> np.ndarray:
    """Parent-choice probabilities w_j / sum w, computed stably."""
    lw = log_fitness(n, p)
    w = np.exp(lw - lw.max())
    return w / w.sum()


def initial_population(
    N: int, L: int, copies_per_haplotype: int, rng: np.random.Generator
) -> np.ndarray:
    """N individuals, each homolog with the given number of copies at random sites."""
    if not 0 <= copies_per_haplotype <= L:
        raise ValueError("need 0 <= copies_per_haplotype <= L")
    G = np.zeros((N, 2, L), bool)
    if copies_per_haplotype > 0:
        idx = np.argsort(rng.random((N, 2, L)), axis=2)[:, :, :copies_per_haplotype]
        np.put_along_axis(G, idx, True, axis=2)
    return G


def _insert(g: np.ndarray, k: np.ndarray, rng: np.random.Generator) -> None:
    """Insert k[r] new copies at distinct uniformly chosen empty sites of row r (in place).

    Rejection sampling: propose uniform sites, keep those that are empty and not
    already proposed for the same row, repeat for the rest. Every accepted site is
    uniform over the empty sites, as required.
    """
    n_rows, L = g.shape
    if np.any(k > L - g.sum(axis=1)):
        raise RuntimeError("a gamete ran out of empty sites; increase L")
    rows = np.repeat(np.arange(n_rows), k)
    while rows.size:
        sites = rng.integers(0, L, rows.size)
        ok = ~g[rows, sites]
        # among proposals for the same (row, site), keep only the first
        flat = rows * L + sites
        _, first = np.unique(flat, return_index=True)
        keep = np.zeros(rows.size, bool)
        keep[first] = True
        ok &= keep
        g[rows[ok], sites[ok]] = True
        rows = rows[~ok]


def make_gametes(
    G: np.ndarray, parents: np.ndarray, p: Params, rng: np.random.Generator
) -> np.ndarray:
    """One gamete from each listed parent: recombination, excision, transposition."""
    L = G.shape[2]
    m = parents.size
    pick = rng.random((m, L)) < 0.5
    g = np.where(pick, G[parents, 0], G[parents, 1])
    if p.v > 0:
        g &= rng.random((m, L)) >= p.v
    if p.u > 0:
        k = rng.binomial(g.sum(axis=1), p.u)
        _insert(g, k, rng)
    return g


def step(G: np.ndarray, p: Params, rng: np.random.Generator) -> np.ndarray:
    """One Wright-Fisher generation with selection. Returns the new population."""
    N = G.shape[0]
    probs = selection_weights(copy_numbers(G), p)
    out = np.empty_like(G)
    for h in range(2):
        parents = rng.choice(N, size=N, p=probs)
        out[:, h] = make_gametes(G, parents, p, rng)
    return out


@dataclass
class Trajectory:
    """Per-generation summaries of a simulation."""

    mean: list = field(default_factory=list)  # mean copy number per individual
    var: list = field(default_factory=list)  # variance across individuals
    occupied_sites: list = field(default_factory=list)  # sites with >= 1 copy in population
    fixed_sites: list = field(default_factory=list)  # sites present in every homolog

    def as_arrays(self) -> dict:
        return {k: np.asarray(v) for k, v in self.__dict__.items()}


def _record(G: np.ndarray, tr: Trajectory) -> None:
    n = copy_numbers(G)
    tr.mean.append(float(n.mean()))
    tr.var.append(float(n.var()))
    occ = G.any(axis=(0, 1))
    tr.occupied_sites.append(int(occ.sum()))
    tr.fixed_sites.append(int(G.all(axis=(0, 1)).sum()))


def simulate(
    G: np.ndarray, p: Params, generations: int, rng: np.random.Generator
) -> tuple[np.ndarray, Trajectory]:
    """Run the model; returns the final population and the trajectory (incl. generation 0)."""
    tr = Trajectory()
    _record(G, tr)
    for _ in range(generations):
        G = step(G, p, rng)
        _record(G, tr)
    return G, tr

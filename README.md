# te-popsim

Simulating transposable elements ("jumping genes") in a population: how they invade,
and when natural selection can stop them. The simulator is checked against exact
mathematical results where they exist, and against standard approximations otherwise.

![TE invasion scenarios](docs/figures/invasion_scenarios.png)

## Some background

Transposable elements are DNA sequences that copy themselves to new places in the
genome. About half of the human genome descends from them. A new TE that enters a
population faces a tug of war: transposition adds copies every generation, while
excision and natural selection against carriers remove them.

Classic population-genetic theory (Charlesworth & Charlesworth 1983; Langley,
Brookfield & Kaplan 1983) shows that if every copy transposes at the same rate and each
extra copy costs the same amount of fitness, selection cannot hold a TE at a stable
level. A stable copy number needs something more: *synergistic* selection, where each
additional copy hurts more than the previous one, or transposition that slows down as
copies accumulate (regulated transposition). This package simulates the first
mechanism individual by individual and checks the simulation against the theory;
regulated transposition is on the roadmap.

## The model

Diploid population of `N` individuals; each chromosome has `L` insertion sites. Per
generation:

1. **Selection.** An individual with `n` copies has fitness `w(n) = exp(-a n - b n²/2)`.
   Each gamete comes from a parent chosen with probability proportional to fitness.
2. **Recombination.** Each site of a gamete comes from one of the parent's two
   chromosomes, with probability 1/2 each, independently (free recombination).
3. **Excision.** Each copy is lost with probability `v`.
4. **Transposition.** Each remaining copy makes a new copy with probability `u`, at a
   uniformly chosen empty site.

## What is checked, and how

| Result | Status | Test |
|---|---|---|
| Expected copies per gamete = (1+u)(1−v)·n/2 | exact | 100 000 gametes from one parent |
| New copies land uniformly on empty sites | exact | chi-square test |
| E[offspring mean \| population] = (1+u)(1−v)·Σ nⱼwⱼ / Σ wⱼ | exact, with selection | 1 500 independent generations |
| Without selection: E[mean at generation t] = ((1+u)(1−v))ᵗ · n₀ | exact | 300 replicate populations |
| Linear selection only (b = 0): no stable equilibrium | exact for the Poisson closure | unit test |
| Equilibrium copy number m* under synergistic selection | approximate (Poisson closure) | long run within 10 % |
| Rule of thumb m* ≈ (1 − 1/c − a) / b with c = (1+u)(1−v); ≈ (u − v − a) / b when u, v are small | approximate, for m* well above 1 | within 3 % of the closure |

The tests of exact means require each simulated mean to lie within four standard errors
of its exact value; the uniformity test is a chi-square test, and the equilibrium test
allows 10 %. All seeds are fixed, so the tests are deterministic; rerun with hundreds of
other seeds, the exact-mean tests never failed. The gamete test is sensitive enough to reject
(1+u−v) in place of (1+u)(1−v), a difference of only u·v = 0.005 (at five standard
errors); errors of that size would slip through the coarser population-level tests.

**An honest caveat.** The equilibrium theory assumes copy numbers are Poisson
distributed. In the simulations they are a few percent more variable than Poisson,
which makes selection slightly more effective, so the simulated equilibrium lies a few
percent below m* in large populations.

## Install and run

```bash
git clone https://github.com/samueladeosun/te-popsim.git
cd te-popsim
pip install -e ".[dev]"
pytest -q                               # about 35 seconds
python examples/invasion_scenarios.py   # reproduces the figure (about a minute)
```

```python
import numpy as np
import tesim as ts

rng = np.random.default_rng(1)
p = ts.Params(u=0.02, v=0.002, b=0.001)  # transposition, excision, synergistic selection
G = ts.initial_population(N=500, L=4000, copies_per_haplotype=4, rng=rng)
G, traj = ts.simulate(G, p, generations=400, rng=rng)
print(traj.mean[-1], ts.closure_equilibrium(p))
```

## Roadmap

- [ ] site frequency spectrum of insertions, compared with Langley–Brookfield–Kaplan
- [ ] transposition regulated by copy number (self-regulation)
- [ ] an interactive version in the browser

## References

- B. Charlesworth and D. Charlesworth (1983). The population dynamics of transposable
  elements. *Genetical Research* 42, 1–27. doi:10.1017/S0016672300021455
- C. H. Langley, J. F. Y. Brookfield and N. Kaplan (1983). Transposable elements in
  Mendelian populations. I. A theory. *Genetics* 104, 457–471.
  doi:10.1093/genetics/104.3.457

## About

I am a PhD student in probability theory at the University of Freiburg, working on
stochastic models of transposable elements. This repository implements classic models
from the literature; it does not contain results from my own papers.

[LinkedIn](https://www.linkedin.com/in/samuel-ayomide-adeosun-5943521a7) · [Website](https://samueladeosun.github.io)

## Acknowledgement

Developed with the help of Claude (Anthropic), an AI assistant.

## License

MIT

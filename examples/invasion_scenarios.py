"""Three fates of a TE invasion, and the copy-number distribution at equilibrium.

Run:  python examples/invasion_scenarios.py
Writes docs/figures/invasion_scenarios.png  (takes about a minute)
"""

from math import exp, lgamma, log
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import tesim as ts

N, L, n0_hap = 500, 4000, 4  # 8 copies per diploid individual at the start
rng = np.random.default_rng(2026)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED = "#1f1f1f", "#6b6b6b"

scenarios = [
    ("no selection", ts.Params(u=0.02, v=0.002), 120, BLUE),
    ("linear selection, a = 0.01", ts.Params(u=0.02, v=0.002, a=0.01), 400, ORANGE),
    ("synergistic selection, b = 0.001", ts.Params(u=0.02, v=0.002, b=0.001), 400, AQUA),
]

fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [1.35, 1]})

final_pop = None
for label, p, T, color in scenarios:
    G0 = ts.initial_population(N, L, n0_hap, rng)
    G, tr = ts.simulate(G0, p, T, rng)
    t = np.arange(T + 1)
    ax.plot(t, tr.mean, color=color, lw=2)
    # Poisson-closure prediction (exact for the no-selection case)
    m, pred = 2.0 * n0_hap, []
    for _ in t:
        pred.append(m)
        m = ts.closure_map(m, p)
    ax.plot(t, pred, color=color, lw=1, ls="--", alpha=0.9)
    ax.annotate(
        label,
        (t[-1], tr.mean[-1]),
        xytext=(4, 6 if p.b > 0 else 0),
        textcoords="offset points",
        color=INK,
        fontsize=8,
        va="center",
    )
    if p.b > 0:
        final_pop, final_p = G, p

m_star = ts.closure_equilibrium(final_p)
ax.axhline(m_star, color=MUTED, lw=0.8, ls=":")
ax.set_yscale("log")
ax.set_xlim(0, 560)
ax.set_xlabel("generation")
ax.set_ylabel("mean TE copies per individual")
ax.set_title("Only synergistic selection contains the TE", fontsize=10, loc="left")
ax.text(404, m_star * 0.86, f"theory: m* = {m_star:.1f}", color=MUTED, fontsize=8, va="top")
ax.text(
    0.02,
    0.97,
    "solid: one simulation run each\ndashed: theory (exact in mean for no selection)",
    transform=ax.transAxes,
    color=MUTED,
    fontsize=8,
    va="top",
)

n = ts.copy_numbers(final_pop)
k = np.arange(n.min(), n.max() + 1)
bx.bar(k, np.bincount(n - n.min()) / n.size, width=0.8, color=AQUA, label="simulation")
lam = n.mean()


pois = [exp(x * log(lam) - lam - lgamma(x + 1)) for x in k]
bx.plot(k, pois, color=INK, lw=1.5, marker="o", ms=3, label=f"Poisson, mean {lam:.1f}")
bx.set_xlabel("TE copies per individual")
bx.set_ylabel("fraction of individuals")
bx.set_title(f"Copy numbers at generation 400 (N = {N})", fontsize=10, loc="left")
bx.legend(frameon=False, fontsize=8)

for a in (ax, bx):
    a.spines[["top", "right"]].set_visible(False)
    a.tick_params(colors=MUTED, labelsize=8)
    a.grid(axis="y", color="#e6e6e6", lw=0.6)
    a.set_axisbelow(True)
fig.tight_layout()

out = Path(__file__).resolve().parents[1] / "docs" / "figures" / "invasion_scenarios.png"
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=150)
print(f"wrote {out};  final means: synergistic {lam:.2f}, m* = {m_star:.2f}")

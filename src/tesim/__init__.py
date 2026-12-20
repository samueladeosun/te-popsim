"""tesim: simulate transposable elements in a population, checked against exact theory."""

from .model import (
    Params,
    Trajectory,
    copy_numbers,
    initial_population,
    make_gametes,
    selection_weights,
    simulate,
    step,
)
from .theory import (
    closure_equilibrium,
    closure_map,
    equilibrium_rule_of_thumb,
    expected_offspring_mean,
    growth_factor,
    neutral_expected_mean,
    tilted_poisson_mean,
)

__version__ = "0.1.0"

__all__ = [
    "Params",
    "Trajectory",
    "closure_equilibrium",
    "closure_map",
    "copy_numbers",
    "equilibrium_rule_of_thumb",
    "expected_offspring_mean",
    "growth_factor",
    "initial_population",
    "make_gametes",
    "neutral_expected_mean",
    "selection_weights",
    "simulate",
    "step",
    "tilted_poisson_mean",
]

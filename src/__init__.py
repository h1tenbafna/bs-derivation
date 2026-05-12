"""
Black-Scholes from First Principles
====================================
A rigorous implementation of Black-Scholes option pricing via three independent methods:
closed-form, finite difference PDE, and Monte Carlo simulation.
"""

from .closed_form import (
    black_scholes_call,
    black_scholes_put,
    implied_volatility,
)
from .greeks import (
    analytical_greeks,
    bump_and_revalue_greeks,
    pathwise_delta,
    likelihood_ratio_delta,
)

__all__ = [
    "black_scholes_call",
    "black_scholes_put",
    "implied_volatility",
    "analytical_greeks",
    "bump_and_revalue_greeks",
    "pathwise_delta",
    "likelihood_ratio_delta",
]

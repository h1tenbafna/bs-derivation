"""
Greeks Computation: Three Methods
===================================
Implements the major Black-Scholes Greeks via three independent methods:

  1. Bump-and-Revalue  — finite difference approximation of partial derivatives
  2. Analytical        — closed-form expressions derived from the BS formula
  3. Pathwise          — Monte Carlo estimator using differentiation inside expectation
  4. Likelihood Ratio  — Monte Carlo estimator using score function weighting

Each method has different strengths.  Analytical Greeks are exact but require
a closed-form solution.  Bump-and-revalue is model-agnostic and works for any
numerical pricer (FD, MC, lattice) but suffers from bump-size sensitivity.
Pathwise and likelihood ratio estimators extend naturally to exotic options where
closed-form derivatives are unavailable.

References
----------
Glasserman (2003), Chapter 7.
Broadie & Glasserman (1996). Estimating security price derivatives using simulation.
"""

import logging
from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

from .closed_form import black_scholes_call, black_scholes_put, _d1_d2

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Bump sizes (as fractions or absolute)
# ---------------------------------------------------------------------------
_BUMP_S_FRAC: float = 0.01       # dS = BUMP_S_FRAC * S (1% of spot)
_BUMP_SIGMA: float = 0.001       # absolute vol bump (10 bps)
_BUMP_T_DAYS: float = 1 / 365   # one calendar day
_BUMP_R: float = 0.0001          # 1 basis point


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class Greeks:
    """Stores the five major option Greeks."""
    delta: float
    gamma: float
    vega: float
    theta: float
    rho: float

    def to_dict(self) -> dict[str, float]:
        return {
            "delta": self.delta,
            "gamma": self.gamma,
            "vega": self.vega,
            "theta": self.theta,
            "rho": self.rho,
        }


# ---------------------------------------------------------------------------
# 1. Bump-and-Revalue
# ---------------------------------------------------------------------------

def bump_and_revalue_greeks(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    option_type: str = "call",
    dS: float | None = None,
    d_sigma: float = _BUMP_SIGMA,
    dT: float = _BUMP_T_DAYS,
    dr: float = _BUMP_R,
) -> Greeks:
    """
    Compute Greeks via bump-and-revalue (finite difference approximation).

    Uses central differences for Delta, Gamma, Vega, and Rho:
        ∂f/∂x ≈ (f(x+h) - f(x-h)) / (2h)
        ∂²f/∂x² ≈ (f(x+h) - 2f(x) + f(x-h)) / h²

    Theta uses a one-sided forward difference (time decrements):
        Theta = (f(T-dT) - f(T)) / dT

    Bump-and-revalue is the industry standard for risk sensitivities in
    exotic products where no closed-form Greeks exist.  The choice of bump
    size involves a trade-off: too large introduces finite-difference error,
    too small amplifies floating-point cancellation errors.

    Parameters
    ----------
    S : float
        Current stock price
    K : float
        Strike price
    T : float
        Time to expiry in years
    r : float
        Risk-free rate
    sigma : float
        Annualised volatility
    option_type : {'call', 'put'}
        Type of option
    dS : float, optional
        Spot bump size; defaults to 1% of S
    d_sigma : float
        Volatility bump size (default: 0.001)
    dT : float
        Time bump in years (default: 1/365)
    dr : float
        Rate bump (default: 0.0001)

    Returns
    -------
    Greeks
        Delta, Gamma, Vega, Theta, Rho computed via bump-and-revalue
    """
    if dS is None:
        dS = _BUMP_S_FRAC * S

    pricer = black_scholes_call if option_type == "call" else black_scholes_put
    V0 = pricer(S, K, T, r, sigma)

    # Delta: central difference in S
    V_up = pricer(S + dS, K, T, r, sigma)
    V_dn = pricer(S - dS, K, T, r, sigma)
    delta = (V_up - V_dn) / (2 * dS)

    # Gamma: second central difference in S
    gamma = (V_up - 2 * V0 + V_dn) / (dS ** 2)

    # Vega: central difference in sigma
    V_vup = pricer(S, K, T, r, sigma + d_sigma)
    V_vdn = pricer(S, K, T, r, sigma - d_sigma)
    vega = (V_vup - V_vdn) / (2 * d_sigma)

    # Theta: forward difference in T (option value decreases as T shrinks)
    if T - dT > 0:
        V_theta = pricer(S, K, T - dT, r, sigma)
    else:
        V_theta = pricer(S, K, T * 0.5, r, sigma)
        dT = T * 0.5
    theta = (V_theta - V0) / dT

    # Rho: central difference in r
    V_rup = pricer(S, K, T, r + dr, sigma)
    V_rdn = pricer(S, K, T, r - dr, sigma)
    rho = (V_rup - V_rdn) / (2 * dr)

    return Greeks(delta=delta, gamma=gamma, vega=vega, theta=theta, rho=rho)


# ---------------------------------------------------------------------------
# 2. Analytical Greeks
# ---------------------------------------------------------------------------

def analytical_greeks(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    option_type: str = "call",
) -> Greeks:
    """
    Compute Black-Scholes Greeks analytically from closed-form expressions.

    Derived by differentiating the Black-Scholes formula directly.
    Delta differs between calls and puts; Gamma, Vega are identical.

    Formulae:
        Delta_call = N(d1)
        Delta_put  = N(d1) - 1 = -N(-d1)
        Gamma      = N'(d1) / (S * sigma * sqrt(T))
        Vega       = S * N'(d1) * sqrt(T)
        Theta_call = -S*N'(d1)*sigma/(2*sqrt(T)) - r*K*exp(-rT)*N(d2)
        Theta_put  = -S*N'(d1)*sigma/(2*sqrt(T)) + r*K*exp(-rT)*N(-d2)
        Rho_call   = K*T*exp(-rT)*N(d2)
        Rho_put    = -K*T*exp(-rT)*N(-d2)

    where N'(x) = exp(-x²/2) / sqrt(2π) is the standard normal PDF.

    Note on sign conventions: Theta is expressed as the change in value
    per unit time (per year).  Market convention often quotes theta per
    calendar day (divide by 365).  We return the annual figure here.

    Parameters
    ----------
    S : float
        Current stock price
    K : float
        Strike price
    T : float
        Time to expiry in years
    r : float
        Risk-free rate
    sigma : float
        Annualised volatility
    option_type : {'call', 'put'}
        Type of option

    Returns
    -------
    Greeks
        Analytically computed Delta, Gamma, Vega, Theta, Rho
    """
    d1, d2 = _d1_d2(S, K, T, r, sigma)
    n_prime_d1 = norm.pdf(d1)   # N'(d1): standard normal PDF
    sqrt_T = np.sqrt(T)
    disc = np.exp(-r * T)

    gamma = n_prime_d1 / (S * sigma * sqrt_T)
    vega = S * n_prime_d1 * sqrt_T

    if option_type == "call":
        delta = norm.cdf(d1)
        theta = (
            -S * n_prime_d1 * sigma / (2 * sqrt_T)
            - r * K * disc * norm.cdf(d2)
        )
        rho = K * T * disc * norm.cdf(d2)
    else:  # put
        delta = norm.cdf(d1) - 1.0   # equivalently: -N(-d1)
        theta = (
            -S * n_prime_d1 * sigma / (2 * sqrt_T)
            + r * K * disc * norm.cdf(-d2)
        )
        rho = -K * T * disc * norm.cdf(-d2)

    return Greeks(delta=delta, gamma=gamma, vega=vega, theta=theta, rho=rho)


# ---------------------------------------------------------------------------
# 3. Pathwise estimator (Monte Carlo delta)
# ---------------------------------------------------------------------------

def pathwise_delta(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    n_paths: int = 100_000,
    option_type: str = "call",
    rng: np.random.Generator | None = None,
) -> tuple[float, float]:
    """
    Estimate option delta via the pathwise (infinitesimal perturbation analysis)
    Monte Carlo estimator.

    For a European call, differentiating the payoff through the expectation:
        Delta = exp(-rT) * E^Q[d/dS0 * max(S_T - K, 0)]
              = exp(-rT) * E^Q[(S_T/S0) * 1_{S_T > K}]

    This follows because S_T = S0 * exp((r - σ²/2)T + σW_T), so
        dS_T/dS0 = S_T/S0

    and the indicator 1_{S_T > K} is the subgradient of max(S_T - K, 0)
    with respect to S_T at all points except S_T = K (a set of measure zero).

    IMPORTANT LIMITATION: The pathwise estimator requires differentiability
    of the payoff in the underlying.  For **discontinuous payoffs** (e.g.,
    digital/binary options), the derivative of the indicator 1_{S_T > K}
    does not exist and the pathwise estimator breaks down (it produces a
    biased estimate).  The **likelihood ratio method** handles discontinuous
    payoffs correctly by differentiating the density rather than the payoff.

    Parameters
    ----------
    S : float
        Current stock price
    K : float
        Strike price
    T : float
        Time to expiry in years
    r : float
        Risk-free rate
    sigma : float
        Annualised volatility
    n_paths : int
        Number of simulation paths
    option_type : {'call', 'put'}
        Option type (pathwise estimator for puts: -1_{S_T < K} * S_T/S0)
    rng : np.random.Generator, optional
        Random number generator

    Returns
    -------
    tuple[float, float]
        (delta estimate, standard error)
    """
    if rng is None:
        rng = np.random.default_rng()

    Z = rng.standard_normal(n_paths)
    S_T = S * np.exp((r - 0.5 * sigma ** 2) * T + sigma * np.sqrt(T) * Z)
    disc = np.exp(-r * T)

    if option_type == "call":
        # dPayoff/dS0 = (S_T/S0) * 1_{S_T > K}
        weights = (S_T / S) * (S_T > K).astype(float)
    else:
        # dPayoff/dS0 = -(S_T/S0) * 1_{S_T < K}
        weights = -(S_T / S) * (S_T < K).astype(float)

    samples = disc * weights
    delta_est = float(np.mean(samples))
    std_err = float(np.std(samples, ddof=1) / np.sqrt(n_paths))

    return delta_est, std_err


# ---------------------------------------------------------------------------
# 4. Likelihood ratio estimator
# ---------------------------------------------------------------------------

def likelihood_ratio_delta(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    n_paths: int = 100_000,
    option_type: str = "call",
    rng: np.random.Generator | None = None,
) -> tuple[float, float]:
    """
    Estimate option delta via the likelihood ratio (score function) estimator.

    Differentiates the density of S_T rather than the payoff, making it
    applicable to **discontinuous payoffs** (digital options, barriers) where
    the pathwise estimator fails.

    For GBM under Q, the log-normal density of S_T given S0 is:
        f(S_T; S0) ∝ exp(-[ln(S_T/S0) - (r-σ²/2)T]² / (2σ²T))

    The score function (log-likelihood derivative with respect to S0) is:
        d ln f / dS0 = [ln(S_T/S0) - (r - σ²/2)*T] / (S0 * σ²*T)
                     = W_T / (S0 * σ * T)

    where W_T is the standardised Brownian increment.  The likelihood ratio
    delta estimator is:
        Delta_LR = exp(-rT) * E^Q[Payoff * d ln f / dS0]

    Trade-off vs pathwise: LR has higher variance than pathwise for smooth
    payoffs, but is the only unbiased estimator for discontinuous payoffs.

    Parameters
    ----------
    S : float
        Current stock price
    K : float
        Strike price
    T : float
        Time to expiry in years
    r : float
        Risk-free rate
    sigma : float
        Annualised volatility
    n_paths : int
        Number of simulation paths
    option_type : {'call', 'put'}
        Option type
    rng : np.random.Generator, optional
        Random number generator

    Returns
    -------
    tuple[float, float]
        (delta estimate, standard error)
    """
    if rng is None:
        rng = np.random.default_rng()

    Z = rng.standard_normal(n_paths)
    S_T = S * np.exp((r - 0.5 * sigma ** 2) * T + sigma * np.sqrt(T) * Z)
    disc = np.exp(-r * T)

    # Payoff
    if option_type == "call":
        payoffs = np.maximum(S_T - K, 0.0)
    else:
        payoffs = np.maximum(K - S_T, 0.0)

    # Score function: d(ln f)/dS0
    # The standardised Brownian increment Z = W_T/(sigma*sqrt(T))
    # d ln f / dS0 = Z / (S * sigma * sqrt(T)) = W_T / (S * sigma^2 * T)
    score = Z / (S * sigma * np.sqrt(T))

    samples = disc * payoffs * score
    delta_est = float(np.mean(samples))
    std_err = float(np.std(samples, ddof=1) / np.sqrt(n_paths))

    return delta_est, std_err


# ---------------------------------------------------------------------------
# Comparison table
# ---------------------------------------------------------------------------

def greeks_comparison_table(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    n_paths: int = 200_000,
    option_type: str = "call",
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """
    Compute Greeks via all four methods and return a comparison table.

    Parameters
    ----------
    S : float
        Stock price
    K : float
        Strike
    T : float
        Time to expiry
    r : float
        Risk-free rate
    sigma : float
        Volatility
    n_paths : int
        Paths for MC-based Greeks
    option_type : {'call', 'put'}
        Option type
    seed : int
        Random seed

    Returns
    -------
    dict[str, dict[str, float]]
        Outer key: method name; inner key: greek name; value: estimate
    """
    rng = np.random.default_rng(seed)

    bnr = bump_and_revalue_greeks(S, K, T, r, sigma, option_type)
    anal = analytical_greeks(S, K, T, r, sigma, option_type)

    pw_delta, pw_se = pathwise_delta(S, K, T, r, sigma, n_paths, option_type, rng=np.random.default_rng(seed))
    lr_delta, lr_se = likelihood_ratio_delta(S, K, T, r, sigma, n_paths, option_type, rng=np.random.default_rng(seed + 1))

    return {
        "Bump-and-Revalue": bnr.to_dict(),
        "Analytical": anal.to_dict(),
        "Pathwise MC": {
            "delta": pw_delta,
            "delta_se": pw_se,
            "gamma": float("nan"),
            "vega": float("nan"),
            "theta": float("nan"),
            "rho": float("nan"),
        },
        "Likelihood Ratio MC": {
            "delta": lr_delta,
            "delta_se": lr_se,
            "gamma": float("nan"),
            "vega": float("nan"),
            "theta": float("nan"),
            "rho": float("nan"),
        },
    }

"""
Black-Scholes Closed-Form Pricing
===================================
Implements the analytical Black-Scholes formulae for European calls and puts,
together with an implied volatility solver via Newton-Raphson / Brent's method.

All formulae follow the derivation in derivation/black_scholes_derivation.md.
"""

import logging
from typing import Literal

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------
# Smallest relative bump used in Newton-Raphson vega calculation
_IV_NEWTON_TOL: float = 1e-8
_IV_NEWTON_MAX_ITER: int = 100
# Bounds on implied volatility search (Brent fallback)
_IV_SIGMA_LO: float = 1e-6
_IV_SIGMA_HI: float = 10.0


# ---------------------------------------------------------------------------
# Core helpers
# ---------------------------------------------------------------------------

def _validate_inputs(S: float, K: float, T: float, sigma: float) -> None:
    """Raise ValueError if any pricing input is non-positive."""
    if S <= 0:
        raise ValueError(f"Stock price S must be positive, got {S}")
    if K <= 0:
        raise ValueError(f"Strike K must be positive, got {K}")
    if T <= 0:
        raise ValueError(f"Time to expiry T must be positive, got {T}")
    if sigma <= 0:
        raise ValueError(f"Volatility sigma must be positive, got {sigma}")


def _d1_d2(
    S: float, K: float, T: float, r: float, sigma: float
) -> tuple[float, float]:
    """
    Compute the d1 and d2 arguments of the Black-Scholes formula.

    d1 = [ln(S/K) + (r + 0.5*sigma^2)*T] / (sigma*sqrt(T))
    d2 = d1 - sigma*sqrt(T)

    Parameters
    ----------
    S : float
        Current stock price
    K : float
        Strike price
    T : float
        Time to expiry in years
    r : float
        Continuously compounded risk-free rate
    sigma : float
        Annualised volatility

    Returns
    -------
    tuple[float, float]
        (d1, d2)
    """
    sqrt_T = np.sqrt(T)
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T
    return d1, d2


# ---------------------------------------------------------------------------
# Pricing functions
# ---------------------------------------------------------------------------

def black_scholes_call(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
) -> float:
    """
    Price a European call option using the Black-Scholes closed-form formula.

    Implements: C = S*N(d1) - K*exp(-rT)*N(d2)
    where d1 = (ln(S/K) + (r + 0.5*sigma^2)*T) / (sigma*sqrt(T))
    and   d2 = d1 - sigma*sqrt(T)

    N(.) is the standard normal CDF.  The derivation of this formula via the
    heat equation change-of-variables is in derivation/black_scholes_derivation.md.

    Parameters
    ----------
    S : float
        Current stock price (must be > 0)
    K : float
        Strike price (must be > 0)
    T : float
        Time to expiry in years (must be > 0)
    r : float
        Risk-free interest rate (continuously compounded, annualised)
    sigma : float
        Volatility of the underlying (annualised, must be > 0)

    Returns
    -------
    float
        European call option price

    Raises
    ------
    ValueError
        If any of S, K, T, sigma are non-positive
    """
    _validate_inputs(S, K, T, sigma)
    d1, d2 = _d1_d2(S, K, T, r, sigma)
    return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)


def black_scholes_put(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
) -> float:
    """
    Price a European put option using the Black-Scholes closed-form formula.

    Implements: P = K*exp(-rT)*N(-d2) - S*N(-d1)

    Derived from the call price via put-call parity:
        P = C - S + K*exp(-rT)

    Put-call parity is model-free and holds for any arbitrage-free model.
    It is the first sanity check applied to any derivatives pricing system.

    Parameters
    ----------
    S : float
        Current stock price (must be > 0)
    K : float
        Strike price (must be > 0)
    T : float
        Time to expiry in years (must be > 0)
    r : float
        Risk-free interest rate (continuously compounded, annualised)
    sigma : float
        Volatility of the underlying (annualised, must be > 0)

    Returns
    -------
    float
        European put option price

    Raises
    ------
    ValueError
        If any of S, K, T, sigma are non-positive
    """
    _validate_inputs(S, K, T, sigma)
    d1, d2 = _d1_d2(S, K, T, r, sigma)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)


def black_scholes_price(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    option_type: Literal["call", "put"] = "call",
) -> float:
    """
    Dispatch to call or put Black-Scholes pricer.

    Parameters
    ----------
    S : float
        Current stock price
    K : float
        Strike price
    T : float
        Time to expiry in years
    r : float
        Risk-free interest rate
    sigma : float
        Annualised volatility
    option_type : {'call', 'put'}
        Type of option

    Returns
    -------
    float
        Option price
    """
    if option_type == "call":
        return black_scholes_call(S, K, T, r, sigma)
    elif option_type == "put":
        return black_scholes_put(S, K, T, r, sigma)
    else:
        raise ValueError(f"option_type must be 'call' or 'put', got '{option_type}'")


# ---------------------------------------------------------------------------
# Implied volatility
# ---------------------------------------------------------------------------

def _bs_vega(S: float, K: float, T: float, r: float, sigma: float) -> float:
    """
    Black-Scholes vega: dC/d(sigma) = S * N'(d1) * sqrt(T).

    Vega is the same for calls and puts (put-call parity implies dC/dsigma = dP/dsigma).
    """
    d1, _ = _d1_d2(S, K, T, r, sigma)
    return S * norm.pdf(d1) * np.sqrt(T)


def implied_volatility(
    market_price: float,
    S: float,
    K: float,
    T: float,
    r: float,
    option_type: Literal["call", "put"] = "call",
    initial_guess: float = 0.20,
) -> tuple[float, dict]:
    """
    Compute implied volatility from an observed market price via Newton-Raphson
    with Brent's method as a fallback.

    The implied volatility is the unique $\\sigma^*$ such that:
        BS(S, K, T, r, sigma^*) = market_price

    Uniqueness follows from the strict monotonicity of the BS price in sigma
    (vega > 0 for finite-maturity options).

    Newton-Raphson update:
        sigma_{n+1} = sigma_n - (BS(sigma_n) - market_price) / Vega(sigma_n)

    Parameters
    ----------
    market_price : float
        Observed option price (must be intrinsic-value consistent)
    S : float
        Current stock price
    K : float
        Strike price
    T : float
        Time to expiry in years
    r : float
        Risk-free interest rate
    option_type : {'call', 'put'}
        Type of option
    initial_guess : float
        Starting point for Newton-Raphson (default: 0.20)

    Returns
    -------
    tuple[float, dict]
        (implied_vol, diagnostics) where diagnostics contains iteration count,
        final residual, and method used ('newton' or 'brent').

    Raises
    ------
    ValueError
        If implied volatility cannot be found (e.g., price outside arbitrage bounds)
    """
    pricer = black_scholes_call if option_type == "call" else black_scholes_put

    # Newton-Raphson
    sigma = initial_guess
    for iteration in range(_IV_NEWTON_MAX_ITER):
        price = pricer(S, K, T, r, sigma)
        residual = price - market_price
        if abs(residual) < _IV_NEWTON_TOL:
            diagnostics = {
                "method": "newton",
                "iterations": iteration + 1,
                "residual": residual,
                "converged": True,
            }
            logger.debug(
                "IV Newton-Raphson converged in %d iterations, residual=%.2e",
                iteration + 1,
                residual,
            )
            return sigma, diagnostics

        vega = _bs_vega(S, K, T, r, sigma)
        if vega < 1e-12:
            # Vega near zero — Newton step is unreliable; break to Brent
            logger.debug("IV Newton-Raphson: vega too small at sigma=%.4f, falling back to Brent", sigma)
            break
        sigma -= residual / vega

        # Keep sigma in a reasonable range during Newton iterations
        sigma = np.clip(sigma, _IV_SIGMA_LO, _IV_SIGMA_HI)

    # Brent's method fallback (globally convergent on [lo, hi])
    logger.debug("IV falling back to Brent's method")
    try:
        def objective(s: float) -> float:
            return pricer(S, K, T, r, s) - market_price

        lo_val = objective(_IV_SIGMA_LO)
        hi_val = objective(_IV_SIGMA_HI)
        if lo_val * hi_val > 0:
            raise ValueError(
                f"Market price {market_price:.6f} is outside the attainable range "
                f"[{pricer(S, K, T, r, _IV_SIGMA_LO):.6f}, "
                f"{pricer(S, K, T, r, _IV_SIGMA_HI):.6f}]"
            )

        iv, result = brentq(
            objective,
            _IV_SIGMA_LO,
            _IV_SIGMA_HI,
            xtol=_IV_NEWTON_TOL,
            full_output=True,
        )
        diagnostics = {
            "method": "brent",
            "iterations": result.iterations,
            "residual": objective(iv),
            "converged": result.converged,
        }
        return iv, diagnostics

    except ValueError as exc:
        raise ValueError(
            f"Implied volatility solver failed: {exc}"
        ) from exc

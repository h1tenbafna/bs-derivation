"""
Monte Carlo Pricing for Black-Scholes
=======================================
Implements risk-neutral Monte Carlo pricing of European options under
Geometric Brownian Motion, with four variance reduction estimators:

  1. Naive Monte Carlo (baseline)
  2. Antithetic variates
  3. Control variate (underlying stock as control)
  4. Antithetic + control variate combined

All estimators use the exact log-normal step (Euler-Maruyama applied to
the log-price SDE), which avoids the bias introduced by naive Euler
discretisation of the price SDE.

Risk-neutral dynamics:
    dS = r*S*dt + sigma*S*dW    under Q

Exact step:
    S(t+dt) = S(t) * exp((r - 0.5*sigma^2)*dt + sigma*sqrt(dt)*Z)
    where Z ~ N(0,1)

References
----------
Glasserman, P. (2003). Monte Carlo Methods in Financial Engineering. Springer.
"""

import logging
import time
from dataclasses import dataclass, field

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
_DEFAULT_N_PATHS: int = 100_000
_DEFAULT_N_STEPS: int = 1     # single-step exact simulation for European options
_CONFIDENCE_LEVEL: float = 1.96   # 95% two-sided confidence interval


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class MCResult:
    """Container for a Monte Carlo pricing result."""
    price: float
    std_error: float
    ci_lower: float
    ci_upper: float
    n_paths: int
    variance: float
    runtime_seconds: float
    estimator: str
    variance_reduction_ratio: float = 1.0   # vs naive MC; populated post-hoc


@dataclass
class MCConvergenceResult:
    """Convergence study results across path counts."""
    n_paths_list: list[int]
    prices: list[float]
    std_errors: list[float]
    runtimes: list[float]
    estimator: str
    variance_reduction_ratios: list[float] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Path simulation
# ---------------------------------------------------------------------------

def simulate_gbm(
    S0: float,
    r: float,
    sigma: float,
    T: float,
    n_paths: int,
    n_steps: int = 1,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    Simulate terminal stock prices under risk-neutral GBM using the exact
    log-normal step.

    We use the exact discretisation rather than the naive Euler step
        S(t+dt) ≈ S(t) * (1 + r*dt + sigma*sqrt(dt)*Z)
    because the naive Euler step introduces a bias of O(dt) in the
    distribution of S_T.  The exact step has zero discretisation error
    for GBM regardless of the number of time steps — a key advantage of
    the log-normal assumption.

    Parameters
    ----------
    S0 : float
        Initial stock price
    r : float
        Risk-free rate (continuously compounded)
    sigma : float
        Annualised volatility
    T : float
        Time to expiry in years
    n_paths : int
        Number of simulation paths
    n_steps : int
        Number of time steps per path (1 is exact for European options)
    rng : np.random.Generator, optional
        Random number generator for reproducibility

    Returns
    -------
    np.ndarray
        Terminal stock prices, shape (n_paths,)
    """
    if rng is None:
        rng = np.random.default_rng()

    dt = T / n_steps
    drift = (r - 0.5 * sigma ** 2) * dt
    diffusion = sigma * np.sqrt(dt)

    # Simulate log-returns and accumulate
    log_S = np.log(S0)
    Z = rng.standard_normal((n_paths, n_steps))
    log_S_T = log_S + np.sum(drift + diffusion * Z, axis=1)
    return np.exp(log_S_T)


# ---------------------------------------------------------------------------
# Payoff functions
# ---------------------------------------------------------------------------

def _call_payoff(S_T: np.ndarray, K: float, r: float, T: float) -> np.ndarray:
    """Discounted call payoff: exp(-rT) * max(S_T - K, 0)."""
    return np.exp(-r * T) * np.maximum(S_T - K, 0.0)


def _put_payoff(S_T: np.ndarray, K: float, r: float, T: float) -> np.ndarray:
    """Discounted put payoff: exp(-rT) * max(K - S_T, 0)."""
    return np.exp(-r * T) * np.maximum(K - S_T, 0.0)


# ---------------------------------------------------------------------------
# Naive Monte Carlo
# ---------------------------------------------------------------------------

def mc_naive(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    n_paths: int = _DEFAULT_N_PATHS,
    option_type: str = "call",
    rng: np.random.Generator | None = None,
) -> MCResult:
    """
    Price a European option via naive Monte Carlo simulation.

    Estimates the risk-neutral expectation:
        C = exp(-rT) * E^Q[max(S_T - K, 0)]

    using the sample mean of discounted payoffs across n_paths independent paths.
    Standard error decays as sigma_payoff / sqrt(n_paths).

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
        Type of option
    rng : np.random.Generator, optional
        Random number generator

    Returns
    -------
    MCResult
        Price estimate, standard error, confidence interval, runtime
    """
    _validate_mc_inputs(S, K, T, sigma, n_paths)
    if rng is None:
        rng = np.random.default_rng()

    t0 = time.perf_counter()
    S_T = simulate_gbm(S, r, sigma, T, n_paths, rng=rng)
    payoff_fn = _call_payoff if option_type == "call" else _put_payoff
    payoffs = payoff_fn(S_T, K, r, T)

    price = float(np.mean(payoffs))
    variance = float(np.var(payoffs, ddof=1))
    std_err = float(np.sqrt(variance / n_paths))
    runtime = time.perf_counter() - t0

    logger.debug("MC Naive: price=%.6f, SE=%.6f, paths=%d", price, std_err, n_paths)

    return MCResult(
        price=price,
        std_error=std_err,
        ci_lower=price - _CONFIDENCE_LEVEL * std_err,
        ci_upper=price + _CONFIDENCE_LEVEL * std_err,
        n_paths=n_paths,
        variance=variance,
        runtime_seconds=runtime,
        estimator="naive",
    )


# ---------------------------------------------------------------------------
# Antithetic variates
# ---------------------------------------------------------------------------

def mc_antithetic(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    n_paths: int = _DEFAULT_N_PATHS,
    option_type: str = "call",
    rng: np.random.Generator | None = None,
) -> MCResult:
    """
    Price a European option via Monte Carlo with antithetic variates.

    For each random draw Z, also uses -Z (its antithetic pair).  If the
    original and antithetic payoffs are negatively correlated, the estimator
    variance is reduced:

        Var[(f(Z) + f(-Z))/2] = (Var[f(Z)] + Cov[f(Z), f(-Z)]) / 2

    For monotone payoffs (calls and puts), f(Z) and f(-Z) are negatively
    correlated, so antithetic variates always reduce variance here.

    The variance reduction factor relative to naive MC is approximately:
        VRF ≈ 1 - Corr[f(Z), f(-Z)]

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
        Number of paths (n_paths/2 pairs)
    option_type : {'call', 'put'}
        Type of option
    rng : np.random.Generator, optional
        Random number generator

    Returns
    -------
    MCResult
        Price estimate, standard error, confidence interval, runtime
    """
    _validate_mc_inputs(S, K, T, sigma, n_paths)
    if rng is None:
        rng = np.random.default_rng()

    n_pairs = n_paths // 2
    t0 = time.perf_counter()

    dt = T  # single exact step
    drift = (r - 0.5 * sigma ** 2) * dt
    diffusion = sigma * np.sqrt(dt)

    Z = rng.standard_normal(n_pairs)
    # Original and antithetic paths
    S_T_pos = S * np.exp(drift + diffusion * Z)
    S_T_neg = S * np.exp(drift - diffusion * Z)

    payoff_fn = _call_payoff if option_type == "call" else _put_payoff
    payoffs_pos = payoff_fn(S_T_pos, K, r, T)
    payoffs_neg = payoff_fn(S_T_neg, K, r, T)

    # Antithetic estimator: average of the pair
    paired_payoffs = 0.5 * (payoffs_pos + payoffs_neg)
    price = float(np.mean(paired_payoffs))
    variance = float(np.var(paired_payoffs, ddof=1))
    std_err = float(np.sqrt(variance / n_pairs))
    runtime = time.perf_counter() - t0

    logger.debug(
        "MC Antithetic: price=%.6f, SE=%.6f, paths=%d (pairs=%d)",
        price, std_err, n_paths, n_pairs,
    )

    return MCResult(
        price=price,
        std_error=std_err,
        ci_lower=price - _CONFIDENCE_LEVEL * std_err,
        ci_upper=price + _CONFIDENCE_LEVEL * std_err,
        n_paths=n_paths,
        variance=variance,
        runtime_seconds=runtime,
        estimator="antithetic",
    )


# ---------------------------------------------------------------------------
# Control variate
# ---------------------------------------------------------------------------

def mc_control_variate(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    n_paths: int = _DEFAULT_N_PATHS,
    option_type: str = "call",
    rng: np.random.Generator | None = None,
) -> MCResult:
    """
    Price a European option via Monte Carlo with control variate.

    Uses the discounted stock price exp(-rT)*S_T as a control variate with
    known expectation S (by the risk-neutral pricing of the stock itself):
        E^Q[exp(-rT)*S_T] = S

    The control variate estimator is:
        f̂_CV = f̄ - b*(ē - S)

    where b is the optimal coefficient minimising variance:
        b* = Cov[f, e] / Var[e]

    Optimal b* is estimated from the same sample.

    Parameters
    ----------
    S : float
        Current stock price (also the known expectation of the control)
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
        Type of option
    rng : np.random.Generator, optional
        Random number generator

    Returns
    -------
    MCResult
        Price estimate, standard error, confidence interval, runtime
    """
    _validate_mc_inputs(S, K, T, sigma, n_paths)
    if rng is None:
        rng = np.random.default_rng()

    t0 = time.perf_counter()
    S_T = simulate_gbm(S, r, sigma, T, n_paths, rng=rng)

    payoff_fn = _call_payoff if option_type == "call" else _put_payoff
    payoffs = payoff_fn(S_T, K, r, T)

    # Control variate: discounted stock price
    control = np.exp(-r * T) * S_T          # sample realisations
    control_mean_known = S                  # E^Q[exp(-rT)*S_T] = S

    # Optimal coefficient b*
    cov_matrix = np.cov(payoffs, control)
    b_star = cov_matrix[0, 1] / cov_matrix[1, 1]

    # Adjusted payoffs
    adjusted = payoffs - b_star * (control - control_mean_known)
    price = float(np.mean(adjusted))
    variance = float(np.var(adjusted, ddof=1))
    std_err = float(np.sqrt(variance / n_paths))
    runtime = time.perf_counter() - t0

    logger.debug(
        "MC Control Variate: price=%.6f, SE=%.6f, b*=%.4f, paths=%d",
        price, std_err, b_star, n_paths,
    )

    return MCResult(
        price=price,
        std_error=std_err,
        ci_lower=price - _CONFIDENCE_LEVEL * std_err,
        ci_upper=price + _CONFIDENCE_LEVEL * std_err,
        n_paths=n_paths,
        variance=variance,
        runtime_seconds=runtime,
        estimator="control_variate",
    )


# ---------------------------------------------------------------------------
# Antithetic + control variate combined
# ---------------------------------------------------------------------------

def mc_antithetic_control(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    n_paths: int = _DEFAULT_N_PATHS,
    option_type: str = "call",
    rng: np.random.Generator | None = None,
) -> MCResult:
    """
    Price a European option combining antithetic variates and a control variate.

    Antithetic pairs (Z, -Z) are formed first, then the within-pair averages
    are used as inputs to the control variate regression.  This combines both
    variance reduction mechanisms.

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
        Number of paths (n_paths/2 pairs for antithetic)
    option_type : {'call', 'put'}
        Type of option
    rng : np.random.Generator, optional
        Random number generator

    Returns
    -------
    MCResult
        Price estimate, standard error, confidence interval, runtime
    """
    _validate_mc_inputs(S, K, T, sigma, n_paths)
    if rng is None:
        rng = np.random.default_rng()

    n_pairs = n_paths // 2
    t0 = time.perf_counter()

    drift = (r - 0.5 * sigma ** 2) * T
    diffusion = sigma * np.sqrt(T)

    Z = rng.standard_normal(n_pairs)
    S_T_pos = S * np.exp(drift + diffusion * Z)
    S_T_neg = S * np.exp(drift - diffusion * Z)

    payoff_fn = _call_payoff if option_type == "call" else _put_payoff

    # Antithetic averages
    paired_payoffs = 0.5 * (payoff_fn(S_T_pos, K, r, T) + payoff_fn(S_T_neg, K, r, T))
    paired_control = 0.5 * np.exp(-r * T) * (S_T_pos + S_T_neg)
    control_mean_known = S

    cov_matrix = np.cov(paired_payoffs, paired_control)
    b_star = cov_matrix[0, 1] / cov_matrix[1, 1]

    adjusted = paired_payoffs - b_star * (paired_control - control_mean_known)
    price = float(np.mean(adjusted))
    variance = float(np.var(adjusted, ddof=1))
    std_err = float(np.sqrt(variance / n_pairs))
    runtime = time.perf_counter() - t0

    logger.debug(
        "MC Antithetic+CV: price=%.6f, SE=%.6f, b*=%.4f, paths=%d",
        price, std_err, b_star, n_paths,
    )

    return MCResult(
        price=price,
        std_error=std_err,
        ci_lower=price - _CONFIDENCE_LEVEL * std_err,
        ci_upper=price + _CONFIDENCE_LEVEL * std_err,
        n_paths=n_paths,
        variance=variance,
        runtime_seconds=runtime,
        estimator="antithetic_control",
    )


# ---------------------------------------------------------------------------
# Convergence study
# ---------------------------------------------------------------------------

def convergence_study(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    n_paths_list: list[int] | None = None,
    option_type: str = "call",
    seed: int = 42,
) -> dict[str, MCConvergenceResult]:
    """
    Run all four MC estimators across a range of path counts and compare.

    For each estimator and each N in n_paths_list, records the price estimate,
    standard error, and runtime.  Also computes variance reduction ratios
    relative to naive MC.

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
    n_paths_list : list[int], optional
        Path counts to test; default [1000, 5000, 10000, 50000, 100000]
    option_type : {'call', 'put'}
        Option type
    seed : int
        Random seed for reproducibility

    Returns
    -------
    dict[str, MCConvergenceResult]
        Results keyed by estimator name
    """
    if n_paths_list is None:
        n_paths_list = [1_000, 5_000, 10_000, 50_000, 100_000]

    estimators = {
        "naive": mc_naive,
        "antithetic": mc_antithetic,
        "control_variate": mc_control_variate,
        "antithetic_control": mc_antithetic_control,
    }

    results: dict[str, MCConvergenceResult] = {
        name: MCConvergenceResult(
            n_paths_list=[],
            prices=[],
            std_errors=[],
            runtimes=[],
            estimator=name,
        )
        for name in estimators
    }

    # Track naive variance for VRF computation
    naive_variances: list[float] = []

    for n in n_paths_list:
        rng = np.random.default_rng(seed)
        naive_result = mc_naive(S, K, T, r, sigma, n, option_type, rng=rng)
        naive_variances.append(naive_result.variance)
        results["naive"].n_paths_list.append(n)
        results["naive"].prices.append(naive_result.price)
        results["naive"].std_errors.append(naive_result.std_error)
        results["naive"].runtimes.append(naive_result.runtime_seconds)

    for name, fn in estimators.items():
        if name == "naive":
            continue
        for i, n in enumerate(n_paths_list):
            rng = np.random.default_rng(seed)
            res = fn(S, K, T, r, sigma, n, option_type, rng=rng)
            vrf = naive_variances[i] / res.variance if res.variance > 0 else 1.0
            results[name].n_paths_list.append(n)
            results[name].prices.append(res.price)
            results[name].std_errors.append(res.std_error)
            results[name].runtimes.append(res.runtime_seconds)
            results[name].variance_reduction_ratios.append(vrf)

    return results


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------

def _validate_mc_inputs(
    S: float,
    K: float,
    T: float,
    sigma: float,
    n_paths: int,
) -> None:
    """Validate Monte Carlo inputs."""
    if S <= 0:
        raise ValueError(f"S must be positive, got {S}")
    if K <= 0:
        raise ValueError(f"K must be positive, got {K}")
    if T <= 0:
        raise ValueError(f"T must be positive, got {T}")
    if sigma <= 0:
        raise ValueError(f"sigma must be positive, got {sigma}")
    if n_paths < 2:
        raise ValueError(f"n_paths must be >= 2, got {n_paths}")

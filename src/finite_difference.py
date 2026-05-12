"""
Finite Difference PDE Solvers for Black-Scholes
=================================================
Implements three finite difference schemes for the Black-Scholes PDE:

    dV/dt + (1/2)*sigma^2*S^2*(d^2V/dS^2) + r*S*(dV/dS) - r*V = 0

Schemes implemented:
  1. Explicit (FTCS) — forward in time, central in space; conditionally stable
  2. Implicit (BTCS) — backward in time, central in space; unconditionally stable
  3. Crank-Nicolson  — average of explicit and implicit; second-order accurate

The PDE is solved on a uniform log-price grid x = ln(S/K), which maps
the semi-infinite S domain [0, S_max] to a finite interval and gives
uniform resolution across moneyness levels.

References
----------
Wilmott, Howison & Dewynne (1995), Chapter 5.
"""

import logging
from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_banded

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
# Minimum spatial grid points (guards against degenerate grids)
_MIN_GRID_POINTS: int = 10


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class FDResult:
    """Container for a finite difference pricing result."""
    price: float
    grid_S: np.ndarray       # spatial grid in S-space
    grid_V: np.ndarray       # option values on the grid at t=0
    scheme: str
    N_space: int
    N_time: int


# ---------------------------------------------------------------------------
# Grid construction
# ---------------------------------------------------------------------------

def _build_log_grid(
    K: float,
    S_max: float,
    N_space: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Build a uniform log-price grid x = ln(S/K) in [-x_max, x_max].

    Working in log-price gives a uniform grid in moneyness space and removes
    the variable coefficient in the diffusion term after substitution.

    Returns
    -------
    x : np.ndarray
        Log-price grid nodes, shape (N_space+1,)
    S : np.ndarray
        Corresponding stock price nodes, shape (N_space+1,)
    dx : float
        Uniform grid spacing in log-price
    """
    x_max = np.log(S_max / K)
    x = np.linspace(-x_max, x_max, N_space + 1)
    S = K * np.exp(x)
    dx = x[1] - x[0]
    return x, S, dx


def _terminal_payoff_call(S: np.ndarray, K: float) -> np.ndarray:
    """Intrinsic value of a European call at expiry: max(S - K, 0)."""
    return np.maximum(S - K, 0.0)


def _boundary_call(S_max: float, K: float, r: float, T_remaining: float) -> float:
    """
    Upper boundary condition for a call option.

    As S -> infinity, the call price approaches the forward price:
        V(S_max, t) ≈ S_max - K * exp(-r * (T - t))
    """
    return S_max - K * np.exp(-r * T_remaining)


# ---------------------------------------------------------------------------
# Explicit scheme (FTCS)
# ---------------------------------------------------------------------------

def price_explicit(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    N_space: int = 200,
    N_time: int = 500,
    S_max_factor: float = 3.0,
    enforce_stability: bool = True,
) -> FDResult:
    """
    Price a European call using the explicit (FTCS) finite difference scheme.

    The explicit scheme discretises the Black-Scholes PDE as:
        (V_i^{n+1} - V_i^n) / dt = L(V^n)

    where L is the spatial differential operator. The scheme is
    **conditionally stable**: the CFL condition requires:
        dt <= dx^2 / sigma^2

    Violation causes exponential blow-up of the numerical solution —
    demonstrated explicitly in tests/test_finite_difference.py.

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
    N_space : int
        Number of spatial grid intervals
    N_time : int
        Number of time steps
    S_max_factor : float
        S_max = S_max_factor * K (grid truncation)
    enforce_stability : bool
        If True, raise an error when the CFL condition is violated.
        Set False only to deliberately observe instability.

    Returns
    -------
    FDResult
        Pricing result with price, grid, and metadata

    Raises
    ------
    ValueError
        If the CFL condition is violated and enforce_stability is True
    """
    _validate_fd_inputs(S, K, T, sigma, N_space, N_time)
    S_max = S_max_factor * K

    x, S_grid, dx = _build_log_grid(K, S_max, N_space)
    dt = T / N_time

    # CFL stability condition for the log-price grid
    # After x = ln(S) transformation, the diffusion coefficient is sigma^2/2
    cfl_limit = dx ** 2 / (sigma ** 2)
    if dt > cfl_limit:
        msg = (
            f"CFL stability violated: dt={dt:.6f} > dx^2/sigma^2={cfl_limit:.6f}. "
            f"Increase N_time or decrease N_space."
        )
        if enforce_stability:
            raise ValueError(msg)
        logger.warning("INSTABILITY WARNING: %s", msg)

    logger.debug(
        "Explicit FD: N_space=%d, N_time=%d, dx=%.4f, dt=%.4f, CFL=%.4f",
        N_space, N_time, dx, dt, dt / cfl_limit,
    )

    # Terminal condition
    V = _terminal_payoff_call(S_grid, K)

    # Coefficient arrays in log-price space
    # After substituting x = ln(S/K), the PDE becomes:
    #   dV/dt + (sigma^2/2)*d^2V/dx^2 + (r - sigma^2/2)*dV/dx - r*V = 0
    alpha = 0.5 * sigma ** 2 * dt / dx ** 2           # diffusion coefficient
    beta = (r - 0.5 * sigma ** 2) * dt / (2 * dx)    # advection coefficient

    lower = alpha - beta
    center = 1.0 - 2.0 * alpha - r * dt
    upper = alpha + beta

    # Time stepping (backward from T to 0)
    for n in range(N_time):
        T_remaining = (n + 1) * dt  # time remaining after this step
        V_new = np.empty_like(V)

        # Interior nodes
        V_new[1:-1] = (
            lower * V[:-2]
            + center * V[1:-1]
            + upper * V[2:]
        )

        # Boundary conditions
        V_new[0] = 0.0  # V(0, t) = 0 for a call
        V_new[-1] = _boundary_call(S_grid[-1], K, r, T_remaining)

        V = V_new

    # Interpolate to find price at the requested S
    price = float(np.interp(S, S_grid, V))
    return FDResult(price=price, grid_S=S_grid, grid_V=V, scheme="explicit", N_space=N_space, N_time=N_time)


# ---------------------------------------------------------------------------
# Implicit scheme (BTCS)
# ---------------------------------------------------------------------------

def price_implicit(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    N_space: int = 200,
    N_time: int = 500,
    S_max_factor: float = 3.0,
) -> FDResult:
    """
    Price a European call using the implicit (BTCS) finite difference scheme.

    The implicit scheme solves a tridiagonal system at each time step:
        A * V^{n+1} = V^n + boundary terms

    where A is a tridiagonal matrix arising from the backward-in-time
    discretisation of L.  The scheme is **unconditionally stable** —
    any choice of dt and dx produces a bounded solution.

    The tridiagonal system is solved using scipy.linalg.solve_banded,
    which implements the Thomas algorithm in Fortran with O(N) complexity.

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
    N_space : int
        Number of spatial grid intervals
    N_time : int
        Number of time steps
    S_max_factor : float
        S_max = S_max_factor * K

    Returns
    -------
    FDResult
        Pricing result with price, grid, and metadata
    """
    _validate_fd_inputs(S, K, T, sigma, N_space, N_time)
    S_max = S_max_factor * K

    x, S_grid, dx = _build_log_grid(K, S_max, N_space)
    dt = T / N_time

    logger.debug(
        "Implicit FD: N_space=%d, N_time=%d, dx=%.4f, dt=%.4f",
        N_space, N_time, dx, dt,
    )

    V = _terminal_payoff_call(S_grid, K)

    alpha = 0.5 * sigma ** 2 * dt / dx ** 2
    beta = (r - 0.5 * sigma ** 2) * dt / (2 * dx)

    lower_d = -(alpha - beta)
    center_d = 1.0 + 2.0 * alpha + r * dt
    upper_d = -(alpha + beta)

    # Build banded matrix in scipy banded storage (3 x N_interior)
    N_int = N_space - 1
    ab = np.zeros((3, N_int))
    ab[0, 1:] = upper_d       # super-diagonal (row 0, shifted right)
    ab[1, :] = center_d       # main diagonal
    ab[2, :-1] = lower_d      # sub-diagonal (row 2, shifted left)

    for n in range(N_time):
        T_remaining = (n + 1) * dt

        rhs = V[1:-1].copy()
        # Apply boundary conditions to RHS
        rhs[0] -= lower_d * 0.0        # V(0) = 0
        rhs[-1] -= upper_d * _boundary_call(S_grid[-1], K, r, T_remaining)

        V_int = solve_banded((1, 1), ab, rhs)

        V[1:-1] = V_int
        V[0] = 0.0
        V[-1] = _boundary_call(S_grid[-1], K, r, T_remaining)

    price = float(np.interp(S, S_grid, V))
    return FDResult(price=price, grid_S=S_grid, grid_V=V, scheme="implicit", N_space=N_space, N_time=N_time)


# ---------------------------------------------------------------------------
# Crank-Nicolson scheme
# ---------------------------------------------------------------------------

def _thomas_algorithm(
    lower: np.ndarray,
    diag: np.ndarray,
    upper: np.ndarray,
    rhs: np.ndarray,
) -> np.ndarray:
    """
    Solve a tridiagonal system A*x = b using the Thomas algorithm.

    Implements the forward-sweep (LU factorisation of the tridiagonal
    matrix) and back-substitution in O(N) operations.  This is a
    textbook demonstration of the algorithm; scipy.linalg.solve_banded
    is equivalent but calls Fortran routines.

    Parameters
    ----------
    lower : np.ndarray
        Sub-diagonal, shape (N-1,); lower[i] is the (i+1, i) entry
    diag : np.ndarray
        Main diagonal, shape (N,)
    upper : np.ndarray
        Super-diagonal, shape (N-1,); upper[i] is the (i, i+1) entry
    rhs : np.ndarray
        Right-hand side vector, shape (N,)

    Returns
    -------
    np.ndarray
        Solution vector x, shape (N,)
    """
    N = len(diag)
    # Work on copies to avoid modifying caller's arrays
    c = upper.copy().astype(float)
    d = rhs.copy().astype(float)
    a = lower.copy().astype(float)
    b = diag.copy().astype(float)

    # Forward sweep
    for i in range(1, N):
        m = a[i - 1] / b[i - 1]
        b[i] -= m * c[i - 1]
        d[i] -= m * d[i - 1]

    # Back substitution
    x = np.empty(N)
    x[-1] = d[-1] / b[-1]
    for i in range(N - 2, -1, -1):
        x[i] = (d[i] - c[i] * x[i + 1]) / b[i]

    return x


def price_crank_nicolson(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    N_space: int = 200,
    N_time: int = 500,
    S_max_factor: float = 3.0,
) -> FDResult:
    """
    Price a European call using the Crank-Nicolson finite difference scheme.

    Crank-Nicolson averages the explicit and implicit schemes, giving
    second-order accuracy in both time and space: O(dt^2 + dx^2).

    The scheme solves the system at each time step:
        A_implicit * V^{n+1} = A_explicit * V^n + boundary terms

    where both A matrices are tridiagonal.  The Thomas algorithm (implemented
    from scratch in _thomas_algorithm) is used for the linear solve.

    Second-order convergence means that halving both grid spacings
    reduces the pricing error by a factor of 4 — demonstrated in the
    convergence study in notebooks/02_finite_difference_solvers.ipynb.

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
    N_space : int
        Number of spatial grid intervals
    N_time : int
        Number of time steps
    S_max_factor : float
        S_max = S_max_factor * K

    Returns
    -------
    FDResult
        Pricing result with price, grid, and metadata
    """
    _validate_fd_inputs(S, K, T, sigma, N_space, N_time)
    S_max = S_max_factor * K

    x, S_grid, dx = _build_log_grid(K, S_max, N_space)
    dt = T / N_time

    logger.debug(
        "Crank-Nicolson FD: N_space=%d, N_time=%d, dx=%.4f, dt=%.4f",
        N_space, N_time, dx, dt,
    )

    V = _terminal_payoff_call(S_grid, K)

    alpha = 0.5 * sigma ** 2 * dt / dx ** 2
    beta = (r - 0.5 * sigma ** 2) * dt / (2 * dx)

    # Implicit half-step coefficients (LHS)
    a_lower = -0.5 * (alpha - beta)
    a_diag = 1.0 + alpha + 0.5 * r * dt
    a_upper = -0.5 * (alpha + beta)

    # Explicit half-step coefficients (RHS)
    b_lower = 0.5 * (alpha - beta)
    b_diag = 1.0 - alpha - 0.5 * r * dt
    b_upper = 0.5 * (alpha + beta)

    N_int = N_space - 1
    lower_vec = np.full(N_int - 1, a_lower)
    diag_vec = np.full(N_int, a_diag)
    upper_vec = np.full(N_int - 1, a_upper)

    for n in range(N_time):
        T_remaining = (n + 1) * dt

        bc_upper = _boundary_call(S_grid[-1], K, r, T_remaining)
        bc_upper_prev = _boundary_call(S_grid[-1], K, r, (n) * dt)

        # Construct RHS from explicit operator applied to current V
        rhs = (
            b_lower * V[:-2]
            + b_diag * V[1:-1]
            + b_upper * V[2:]
        )
        # Boundary contributions to RHS
        rhs[0] -= a_lower * 0.0    # lower BC: V=0
        rhs[-1] -= a_upper * bc_upper
        # Explicit part of boundary (from previous time step)
        rhs[0] -= b_lower * 0.0
        rhs[-1] -= b_upper * bc_upper_prev

        V_int = _thomas_algorithm(lower_vec, diag_vec, upper_vec, rhs)

        V[1:-1] = V_int
        V[0] = 0.0
        V[-1] = bc_upper

    price = float(np.interp(S, S_grid, V))
    return FDResult(price=price, grid_S=S_grid, grid_V=V, scheme="crank_nicolson", N_space=N_space, N_time=N_time)


# ---------------------------------------------------------------------------
# Convergence study
# ---------------------------------------------------------------------------

def convergence_study_cn(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    reference_price: float,
    N_space_values: list[int] | None = None,
    N_time_factor: int = 4,
) -> dict:
    """
    Run a Crank-Nicolson convergence study across a sequence of grid refinements.

    For each N in N_space_values, the pricing error |price - reference| is
    computed.  Plotting log(error) vs log(N) should give a slope of -2,
    confirming second-order convergence.

    Parameters
    ----------
    S : float
        Stock price for pricing
    K : float
        Strike price
    T : float
        Time to expiry in years
    r : float
        Risk-free rate
    sigma : float
        Volatility
    reference_price : float
        Reference price (typically closed-form Black-Scholes)
    N_space_values : list[int], optional
        Spatial grid sizes to test; default [50, 100, 200, 400, 800]
    N_time_factor : int
        N_time = N_time_factor * N_space (maintains dt/dx^2 ratio)

    Returns
    -------
    dict with keys:
        'N_space'  : list of grid sizes
        'prices'   : list of CN prices
        'errors'   : list of absolute errors
        'log_N'    : log(N_space)
        'log_err'  : log(error)
        'slope'    : estimated convergence order from linear regression
    """
    if N_space_values is None:
        N_space_values = [50, 100, 200, 400, 800]

    prices = []
    errors = []

    for N in N_space_values:
        N_time = N_time_factor * N
        result = price_crank_nicolson(S, K, T, r, sigma, N_space=N, N_time=N_time)
        err = abs(result.price - reference_price)
        prices.append(result.price)
        errors.append(err)
        logger.info("CN convergence: N=%4d, price=%.6f, error=%.2e", N, result.price, err)

    log_N = np.log(N_space_values)
    log_err = np.log(errors)
    slope = float(np.polyfit(log_N, log_err, 1)[0])

    return {
        "N_space": N_space_values,
        "prices": prices,
        "errors": errors,
        "log_N": log_N.tolist(),
        "log_err": log_err.tolist(),
        "slope": slope,
    }


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------

def _validate_fd_inputs(
    S: float,
    K: float,
    T: float,
    sigma: float,
    N_space: int,
    N_time: int,
) -> None:
    """Validate finite difference inputs."""
    if S <= 0:
        raise ValueError(f"S must be positive, got {S}")
    if K <= 0:
        raise ValueError(f"K must be positive, got {K}")
    if T <= 0:
        raise ValueError(f"T must be positive, got {T}")
    if sigma <= 0:
        raise ValueError(f"sigma must be positive, got {sigma}")
    if N_space < _MIN_GRID_POINTS:
        raise ValueError(f"N_space must be >= {_MIN_GRID_POINTS}, got {N_space}")
    if N_time < 1:
        raise ValueError(f"N_time must be >= 1, got {N_time}")

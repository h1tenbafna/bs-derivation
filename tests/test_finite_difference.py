"""
Tests for finite difference Black-Scholes solvers.

Validates:
  - All three schemes (explicit, implicit, Crank-Nicolson) agree with closed-form
  - Explicit scheme blows up when CFL condition is violated
  - Crank-Nicolson achieves second-order convergence in N
  - Thomas algorithm correctness vs scipy reference
"""

import sys
import math

import numpy as np
import pytest

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent.parent))

from src.closed_form import black_scholes_call
from src.finite_difference import (
    price_explicit,
    price_implicit,
    price_crank_nicolson,
    convergence_study_cn,
    _thomas_algorithm,
)


# ---------------------------------------------------------------------------
# Reference parameters (ATM, 1-year call)
# ---------------------------------------------------------------------------

S, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.20
CF_REF = black_scholes_call(S, K, T, r, sigma)


# ---------------------------------------------------------------------------
# Scheme accuracy vs closed-form
# ---------------------------------------------------------------------------

class TestSchemeAccuracy:
    """All three FD schemes must price within tolerance of closed-form."""

    def test_explicit_accuracy(self):
        result = price_explicit(S, K, T, r, sigma, N_space=200, N_time=2000)
        rel_err = abs(result.price - CF_REF) / CF_REF
        assert rel_err < 5e-3, (
            f"Explicit FD: price={result.price:.6f}, CF={CF_REF:.6f}, rel_err={rel_err:.4%}"
        )

    def test_implicit_accuracy(self):
        result = price_implicit(S, K, T, r, sigma, N_space=200, N_time=500)
        rel_err = abs(result.price - CF_REF) / CF_REF
        assert rel_err < 1e-3, (
            f"Implicit FD: price={result.price:.6f}, CF={CF_REF:.6f}, rel_err={rel_err:.4%}"
        )

    def test_crank_nicolson_accuracy(self):
        result = price_crank_nicolson(S, K, T, r, sigma, N_space=200, N_time=500)
        rel_err = abs(result.price - CF_REF) / CF_REF
        assert rel_err < 1e-3, (
            f"CN FD: price={result.price:.6f}, CF={CF_REF:.6f}, rel_err={rel_err:.4%}"
        )

    @pytest.mark.parametrize("spot,strike,maturity,n_space,n_time,s_max", [
        (90,  100, 0.5,  200, 500,  3.0),
        (110, 100, 0.25, 200, 500,  3.0),
        (100, 100, 2.0,  300, 1000, 5.0),   # wider grid for long maturity
        (80,  100, 1.0,  200, 500,  3.0),
    ])
    def test_cn_across_moneyness(self, spot, strike, maturity, n_space, n_time, s_max):
        cf = black_scholes_call(spot, strike, maturity, r, sigma)
        fd = price_crank_nicolson(
            spot, strike, maturity, r, sigma,
            N_space=n_space, N_time=n_time, S_max_factor=s_max,
        )
        if cf > 1e-4:
            rel_err = abs(fd.price - cf) / cf
            assert rel_err < 1e-3, (
                f"CN S={spot},K={strike},T={maturity}: price={fd.price:.6f}, CF={cf:.6f}, rel_err={rel_err:.4%}"
            )


# ---------------------------------------------------------------------------
# CFL instability demonstration
# ---------------------------------------------------------------------------

class TestExplicitStability:
    """Explicit scheme should blow up when the CFL condition is violated."""

    def test_cfl_enforced_by_default(self):
        """With enforce_stability=True, a CFL violation should raise ValueError."""
        with pytest.raises(ValueError, match="CFL"):
            # Very coarse time grid relative to spatial grid: dt >> dx^2/sigma^2
            price_explicit(S, K, T, r, sigma, N_space=200, N_time=10, enforce_stability=True)

    def test_cfl_violation_produces_instability(self):
        """With enforce_stability=False, the result should be non-physical (nan or very large)."""
        try:
            result = price_explicit(
                S, K, T, r, sigma,
                N_space=200, N_time=10,  # severely under-resolved in time
                enforce_stability=False,
            )
            # If it didn't blow up to nan/inf, the price should be wildly wrong
            price_is_nonphysical = (
                not math.isfinite(result.price)
                or result.price < 0
                or result.price > 10 * S
            )
            assert price_is_nonphysical, (
                f"Expected instability with CFL violation but got price={result.price:.4f}"
            )
        except (FloatingPointError, OverflowError, ValueError):
            pass  # Any of these indicate instability — test passes

    def test_stable_explicit_with_sufficient_time_steps(self):
        """With enough time steps to satisfy CFL, explicit scheme should be accurate."""
        result = price_explicit(S, K, T, r, sigma, N_space=100, N_time=5000)
        rel_err = abs(result.price - CF_REF) / CF_REF
        assert rel_err < 5e-3, (
            f"Stable explicit FD: price={result.price:.6f}, CF={CF_REF:.6f}"
        )


# ---------------------------------------------------------------------------
# Crank-Nicolson second-order convergence
# ---------------------------------------------------------------------------

class TestCNConvergence:
    """
    Crank-Nicolson must exhibit second-order convergence: O(dx^2 + dt^2).
    Halving the grid spacing should reduce error by ~4x.
    The log-log slope of error vs N should be approximately -2.
    """

    def test_second_order_convergence(self):
        study = convergence_study_cn(
            S, K, T, r, sigma,
            reference_price=CF_REF,
            N_space_values=[50, 100, 200, 400],
            N_time_factor=4,
        )
        slope = study["slope"]
        # Allow some tolerance; perfectly second-order gives slope = -2
        assert slope < -1.5, (
            f"CN convergence slope {slope:.3f} suggests less than first-order convergence"
        )
        assert slope > -3.0, (
            f"CN convergence slope {slope:.3f} is unexpectedly steep (possible issue)"
        )

    def test_error_halving_on_grid_refinement(self):
        """Halving N should reduce error by approximately 4x."""
        r1 = price_crank_nicolson(S, K, T, r, sigma, N_space=100, N_time=400)
        r2 = price_crank_nicolson(S, K, T, r, sigma, N_space=200, N_time=800)
        err1 = abs(r1.price - CF_REF)
        err2 = abs(r2.price - CF_REF)
        if err1 > 1e-8 and err2 > 1e-8:
            reduction = err1 / err2
            assert reduction > 2.0, (
                f"Expected error reduction >2x on grid refinement, got {reduction:.2f}x"
            )


# ---------------------------------------------------------------------------
# Thomas algorithm correctness
# ---------------------------------------------------------------------------

class TestThomasAlgorithm:
    """Thomas algorithm must solve tridiagonal systems correctly."""

    def test_simple_system(self):
        # Known tridiagonal system with analytic solution
        N = 5
        lower = np.full(N - 1, -1.0)
        diag = np.full(N, 4.0)
        upper = np.full(N - 1, -1.0)
        rhs = np.array([2.0, 1.0, 1.0, 1.0, 2.0])

        x = _thomas_algorithm(lower, diag, upper, rhs)

        # Verify A*x = rhs
        Ax = np.zeros(N)
        Ax[0] = diag[0] * x[0] + upper[0] * x[1]
        for i in range(1, N - 1):
            Ax[i] = lower[i - 1] * x[i - 1] + diag[i] * x[i] + upper[i] * x[i + 1]
        Ax[-1] = lower[-1] * x[-2] + diag[-1] * x[-1]

        np.testing.assert_allclose(Ax, rhs, atol=1e-12)

    def test_large_system_vs_numpy(self):
        """Thomas algorithm should match numpy.linalg.solve on a random tridiagonal system."""
        rng = np.random.default_rng(0)
        N = 100
        lower = rng.uniform(-2, -0.5, N - 1)
        diag = rng.uniform(5, 10, N)       # diagonally dominant for stability
        upper = rng.uniform(-2, -0.5, N - 1)
        rhs = rng.uniform(0, 1, N)

        # Build full matrix for numpy comparison
        A = np.diag(diag) + np.diag(lower, -1) + np.diag(upper, 1)
        x_np = np.linalg.solve(A, rhs)
        x_th = _thomas_algorithm(lower, diag, upper, rhs)

        np.testing.assert_allclose(x_th, x_np, rtol=1e-10)


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------

class TestFDInputValidation:
    def test_invalid_S(self):
        with pytest.raises(ValueError):
            price_crank_nicolson(-1, K, T, r, sigma)

    def test_invalid_sigma(self):
        with pytest.raises(ValueError):
            price_crank_nicolson(S, K, T, r, 0.0)

    def test_invalid_N_space(self):
        with pytest.raises(ValueError):
            price_crank_nicolson(S, K, T, r, sigma, N_space=2)

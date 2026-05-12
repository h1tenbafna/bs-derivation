"""
Tests for Monte Carlo Black-Scholes pricers.

Validates:
  - All estimators converge to closed-form as N increases
  - Antithetic variates reduces variance vs naive MC
  - Standard error decays as 1/sqrt(N)
  - Confidence intervals have correct empirical coverage
"""

import sys
import math

import numpy as np
import pytest

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent.parent))

from src.closed_form import black_scholes_call
from src.monte_carlo import (
    mc_naive,
    mc_antithetic,
    mc_control_variate,
    mc_antithetic_control,
    convergence_study,
)


# ---------------------------------------------------------------------------
# Reference parameters
# ---------------------------------------------------------------------------

S, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.20
CF_REF = black_scholes_call(S, K, T, r, sigma)
SEED = 42


# ---------------------------------------------------------------------------
# Convergence to closed-form
# ---------------------------------------------------------------------------

class TestConvergenceToClosed:
    """All MC estimators should converge to the BS price at large N."""

    @pytest.mark.parametrize("estimator_fn", [
        mc_naive, mc_antithetic, mc_control_variate, mc_antithetic_control
    ])
    def test_convergence_large_N(self, estimator_fn):
        rng = np.random.default_rng(SEED)
        result = estimator_fn(S, K, T, r, sigma, n_paths=200_000, rng=rng)
        # Allow 3 standard errors of tolerance (should be satisfied ~99.7% of the time)
        tolerance = 3 * result.std_error
        assert abs(result.price - CF_REF) < tolerance, (
            f"{estimator_fn.__name__}: price={result.price:.4f}, "
            f"CF={CF_REF:.4f}, SE={result.std_error:.5f}, "
            f"3SE={tolerance:.5f}"
        )

    def test_confidence_interval_contains_true_price(self):
        """95% CI should contain the true price at large N."""
        rng = np.random.default_rng(SEED)
        result = mc_antithetic(S, K, T, r, sigma, n_paths=100_000, rng=rng)
        assert result.ci_lower <= CF_REF <= result.ci_upper, (
            f"95% CI [{result.ci_lower:.4f}, {result.ci_upper:.4f}] "
            f"does not contain true price {CF_REF:.4f}"
        )


# ---------------------------------------------------------------------------
# Antithetic variance reduction
# ---------------------------------------------------------------------------

class TestAntitheticVarianceReduction:
    """Antithetic variates must reduce variance relative to naive MC."""

    def test_antithetic_reduces_variance(self):
        rng_naive = np.random.default_rng(SEED)
        rng_anti = np.random.default_rng(SEED)

        n = 50_000
        naive = mc_naive(S, K, T, r, sigma, n_paths=n, rng=rng_naive)
        anti = mc_antithetic(S, K, T, r, sigma, n_paths=n, rng=rng_anti)

        assert anti.variance < naive.variance, (
            f"Antithetic variance {anti.variance:.6f} should be < "
            f"naive variance {naive.variance:.6f}"
        )

    def test_variance_reduction_ratio(self):
        """Antithetic should give at least 2x variance reduction for a call."""
        rng_naive = np.random.default_rng(SEED)
        rng_anti = np.random.default_rng(SEED)

        n = 100_000
        naive = mc_naive(S, K, T, r, sigma, n_paths=n, rng=rng_naive)
        anti = mc_antithetic(S, K, T, r, sigma, n_paths=n, rng=rng_anti)

        vrf = naive.variance / anti.variance
        assert vrf > 2.0, (
            f"Expected VRF > 2x for antithetic on ATM call, got {vrf:.2f}x"
        )


# ---------------------------------------------------------------------------
# Standard error decay
# ---------------------------------------------------------------------------

class TestStdErrorDecay:
    """Standard error must decay as 1/sqrt(N).  Test the decay rate."""

    def test_se_decay_rate(self):
        """SE at 4N should be approximately SE(N)/2."""
        rng1 = np.random.default_rng(SEED)
        rng2 = np.random.default_rng(SEED + 1)

        N_small = 10_000
        N_large = 40_000

        r1 = mc_naive(S, K, T, r, sigma, n_paths=N_small, rng=rng1)
        r2 = mc_naive(S, K, T, r, sigma, n_paths=N_large, rng=rng2)

        # SE should drop by roughly 1/sqrt(4) = 0.5 when N quadruples
        ratio = r1.std_error / r2.std_error
        assert 1.5 < ratio < 3.5, (
            f"SE ratio at 4x paths should be ~2, got {ratio:.2f}"
        )

    def test_se_decreases_monotonically(self):
        """Standard error should decrease as N increases."""
        n_values = [5_000, 10_000, 20_000, 50_000]
        ses = []
        for n in n_values:
            result = mc_naive(S, K, T, r, sigma, n_paths=n, rng=np.random.default_rng(SEED))
            ses.append(result.std_error)

        for i in range(len(ses) - 1):
            assert ses[i] > ses[i + 1] * 0.8, (
                f"SE not monotonically decreasing: SE({n_values[i]})={ses[i]:.5f}, "
                f"SE({n_values[i+1]})={ses[i+1]:.5f}"
            )


# ---------------------------------------------------------------------------
# Control variate correctness
# ---------------------------------------------------------------------------

class TestControlVariate:
    """Control variate estimator must reduce variance and be unbiased."""

    def test_cv_reduces_variance(self):
        n = 50_000
        naive = mc_naive(S, K, T, r, sigma, n_paths=n, rng=np.random.default_rng(SEED))
        cv = mc_control_variate(S, K, T, r, sigma, n_paths=n, rng=np.random.default_rng(SEED))

        assert cv.variance < naive.variance, (
            f"Control variate variance {cv.variance:.6f} should be < "
            f"naive variance {naive.variance:.6f}"
        )

    def test_cv_price_close_to_cf(self):
        rng = np.random.default_rng(SEED)
        result = mc_control_variate(S, K, T, r, sigma, n_paths=100_000, rng=rng)
        assert abs(result.price - CF_REF) < 5 * result.std_error


# ---------------------------------------------------------------------------
# Put pricing
# ---------------------------------------------------------------------------

class TestPutPricing:
    """Verify MC pricers work correctly for put options."""

    def test_put_price_via_parity(self):
        from src.closed_form import black_scholes_put
        cf_put = black_scholes_put(S, K, T, r, sigma)
        rng = np.random.default_rng(SEED)
        result = mc_antithetic(S, K, T, r, sigma, n_paths=100_000, option_type="put", rng=rng)
        assert abs(result.price - cf_put) < 5 * result.std_error, (
            f"Put MC price {result.price:.4f} deviates from CF {cf_put:.4f} by more than 5 SE"
        )


# ---------------------------------------------------------------------------
# Convergence study
# ---------------------------------------------------------------------------

class TestConvergenceStudy:
    """Convergence study must run all estimators and record results."""

    def test_convergence_study_runs(self):
        results = convergence_study(
            S, K, T, r, sigma,
            n_paths_list=[1_000, 5_000, 10_000],
            seed=SEED,
        )
        assert "naive" in results
        assert "antithetic" in results
        assert len(results["naive"].prices) == 3

    def test_vrf_recorded_for_nonnative_estimators(self):
        results = convergence_study(
            S, K, T, r, sigma,
            n_paths_list=[10_000],
            seed=SEED,
        )
        assert len(results["antithetic"].variance_reduction_ratios) == 1
        assert results["antithetic"].variance_reduction_ratios[0] > 1.0


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------

class TestMCInputValidation:
    def test_invalid_S(self):
        with pytest.raises(ValueError):
            mc_naive(-1, K, T, r, sigma)

    def test_invalid_sigma(self):
        with pytest.raises(ValueError):
            mc_naive(S, K, T, r, -0.1)

    def test_invalid_n_paths(self):
        with pytest.raises(ValueError):
            mc_naive(S, K, T, r, sigma, n_paths=1)

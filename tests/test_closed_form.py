"""
Tests for Black-Scholes closed-form pricing.

Validates:
  - Put-call parity (model-free, must hold exactly)
  - Deep ITM call price approaches intrinsic value as sigma -> 0
  - Deep OTM call price approaches 0 as sigma -> 0
  - ATM approximation: C ≈ S * sigma * sqrt(T / (2*pi))
  - Comparison to QuantLib EuropeanOption for 20 parameter combinations
  - Implied volatility inversion round-trip
"""

import math
import sys

import numpy as np
import pytest

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent.parent))

from src.closed_form import (
    black_scholes_call,
    black_scholes_put,
    black_scholes_price,
    implied_volatility,
)

# ---------------------------------------------------------------------------
# QuantLib import (optional — tests skip if not installed)
# ---------------------------------------------------------------------------
try:
    import QuantLib as ql
    QUANTLIB_AVAILABLE = True
except ImportError:
    QUANTLIB_AVAILABLE = False


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def ql_european_price(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    option_type: str = "call",
) -> tuple[float, float]:
    """
    Price a European option via QuantLib for reference comparison.

    Returns (ql_price, effective_T) where effective_T is the exact time-to-expiry
    that QuantLib uses after converting to an integer number of days.
    We use SimpleDayCounter so that T_effective = days / 365, matching our formula.
    """
    ql_type = ql.Option.Call if option_type == "call" else ql.Option.Put
    payoff = ql.PlainVanillaPayoff(ql_type, K)
    today = ql.Date.todaysDate()
    days = int(round(T * 365))
    expiry = today + days
    exercise = ql.EuropeanExercise(expiry)

    # SimpleDayCounter counts calendar days: dcf = days/365
    dc = ql.SimpleDayCounter()
    T_effective = dc.yearFraction(today, expiry)

    spot_h = ql.QuoteHandle(ql.SimpleQuote(S))
    rf_h = ql.YieldTermStructureHandle(
        ql.FlatForward(today, ql.QuoteHandle(ql.SimpleQuote(r)), dc)
    )
    div_h = ql.YieldTermStructureHandle(
        ql.FlatForward(today, ql.QuoteHandle(ql.SimpleQuote(0.0)), dc)
    )
    vol_h = ql.BlackVolTermStructureHandle(
        ql.BlackConstantVol(today, ql.NullCalendar(), ql.QuoteHandle(ql.SimpleQuote(sigma)), dc)
    )
    bsm = ql.BlackScholesMertonProcess(spot_h, div_h, rf_h, vol_h)

    option = ql.VanillaOption(payoff, exercise)
    option.setPricingEngine(ql.AnalyticEuropeanEngine(bsm))
    return option.NPV(), T_effective


# ---------------------------------------------------------------------------
# Parameter grids
# ---------------------------------------------------------------------------

PCP_PARAMS = [
    (100, 100, 1.0, 0.05, 0.20),
    (90,  100, 0.5, 0.05, 0.25),
    (110, 100, 0.25, 0.03, 0.15),
    (80,  100, 2.0, 0.07, 0.30),
    (120, 100, 1.0, 0.05, 0.20),
    (100, 90,  1.0, 0.05, 0.20),
    (100, 110, 0.75, 0.04, 0.18),
    (50,  100, 1.0, 0.05, 0.40),
    (200, 100, 0.5, 0.06, 0.22),
    (100, 100, 0.1, 0.05, 0.20),
]

QL_PARAMS = [
    (100, 100, 1.0,  0.05, 0.20, "call"),
    (100, 100, 1.0,  0.05, 0.20, "put"),
    (90,  100, 0.5,  0.05, 0.25, "call"),
    (90,  100, 0.5,  0.05, 0.25, "put"),
    (110, 100, 0.25, 0.03, 0.15, "call"),
    (110, 100, 0.25, 0.03, 0.15, "put"),
    (80,  100, 2.0,  0.07, 0.30, "call"),
    (80,  100, 2.0,  0.07, 0.30, "put"),
    (120, 100, 1.0,  0.05, 0.10, "call"),
    (120, 100, 1.0,  0.05, 0.10, "put"),
    (100, 90,  1.0,  0.05, 0.20, "call"),
    (100, 90,  1.0,  0.05, 0.20, "put"),
    (100, 110, 0.75, 0.04, 0.18, "call"),
    (100, 110, 0.75, 0.04, 0.18, "put"),
    (50,  100, 1.0,  0.05, 0.40, "call"),
    (50,  100, 1.0,  0.05, 0.40, "put"),
    (200, 100, 0.5,  0.06, 0.22, "call"),
    (200, 100, 0.5,  0.06, 0.22, "put"),
    (100, 100, 0.1,  0.05, 0.20, "call"),
    (100, 100, 0.1,  0.05, 0.20, "put"),
]


# ---------------------------------------------------------------------------
# Put-call parity
# ---------------------------------------------------------------------------

class TestPutCallParity:
    """Put-call parity: C - P = S - K*exp(-rT).  Model-free no-arbitrage identity."""

    @pytest.mark.parametrize("S,K,T,r,sigma", PCP_PARAMS)
    def test_parity(self, S, K, T, r, sigma):
        C = black_scholes_call(S, K, T, r, sigma)
        P = black_scholes_put(S, K, T, r, sigma)
        lhs = C - P
        rhs = S - K * math.exp(-r * T)
        assert abs(lhs - rhs) < 1e-10, (
            f"Put-call parity violated: C-P={lhs:.8f}, S-Ke^(-rT)={rhs:.8f}"
        )


# ---------------------------------------------------------------------------
# Deep ITM / OTM limiting behaviour
# ---------------------------------------------------------------------------

class TestLimitingBehaviour:
    """
    Verify Black-Scholes degenerates correctly as sigma -> 0.

    Deep ITM call: C -> S - K*exp(-rT)  (no optionality, deterministic payoff)
    Deep OTM call: C -> 0               (certain to expire worthless)
    """

    def test_deep_itm_call_approaches_intrinsic(self):
        S, K, T, r = 150.0, 100.0, 1.0, 0.05
        intrinsic = S - K * math.exp(-r * T)
        C = black_scholes_call(S, K, T, r, sigma=0.001)
        assert abs(C - intrinsic) < 0.01, (
            f"Deep ITM call should approach intrinsic {intrinsic:.4f}, got {C:.4f}"
        )

    def test_deep_otm_call_approaches_zero(self):
        S, K, T, r = 50.0, 100.0, 1.0, 0.05
        C = black_scholes_call(S, K, T, r, sigma=0.001)
        assert C < 1e-6, f"Deep OTM call should be near 0, got {C:.8f}"

    def test_deep_itm_put_approaches_zero(self):
        S, K, T, r = 150.0, 100.0, 1.0, 0.05
        P = black_scholes_put(S, K, T, r, sigma=0.001)
        assert P < 1e-6, f"Deep ITM put should be near 0, got {P:.8f}"

    def test_deep_otm_put_approaches_intrinsic(self):
        S, K, T, r = 50.0, 100.0, 1.0, 0.05
        intrinsic = K * math.exp(-r * T) - S
        P = black_scholes_put(S, K, T, r, sigma=0.001)
        assert abs(P - intrinsic) < 0.01, (
            f"Deep OTM put should approach intrinsic {intrinsic:.4f}, got {P:.4f}"
        )


# ---------------------------------------------------------------------------
# ATM approximation
# ---------------------------------------------------------------------------

class TestATMApproximation:
    """
    For ATM options (S ≈ K), the call price has the approximation:
        C ≈ S * sigma * sqrt(T / (2*pi))

    This follows from expanding N(d1) and N(d2) around d1 ≈ d2 ≈ 0.
    Useful for quick estimation and as a sanity check.
    """

    @pytest.mark.parametrize("sigma,T", [(0.20, 1.0), (0.30, 0.5), (0.15, 2.0)])
    def test_atm_approximation(self, sigma, T):
        S = K = 100.0
        r = 0.0     # zero rate makes ATM approximation exact
        C = black_scholes_call(S, K, T, r, sigma)
        approx = S * sigma * math.sqrt(T / (2 * math.pi))
        rel_err = abs(C - approx) / C
        assert rel_err < 0.02, (
            f"ATM approx error {rel_err:.2%} exceeds 2% for sigma={sigma}, T={T}"
        )


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------

class TestInputValidation:
    """Black-Scholes pricer must reject invalid inputs."""

    @pytest.mark.parametrize("bad_S", [-1.0, 0.0])
    def test_invalid_S(self, bad_S):
        with pytest.raises(ValueError, match="S"):
            black_scholes_call(bad_S, 100, 1.0, 0.05, 0.20)

    @pytest.mark.parametrize("bad_sigma", [-0.1, 0.0])
    def test_invalid_sigma(self, bad_sigma):
        with pytest.raises(ValueError, match="sigma"):
            black_scholes_call(100, 100, 1.0, 0.05, bad_sigma)

    def test_invalid_T(self):
        with pytest.raises(ValueError, match="T"):
            black_scholes_call(100, 100, -1.0, 0.05, 0.20)

    def test_invalid_K(self):
        with pytest.raises(ValueError, match="K"):
            black_scholes_call(100, 0.0, 1.0, 0.05, 0.20)


# ---------------------------------------------------------------------------
# QuantLib comparison (20 parameter combinations)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not QUANTLIB_AVAILABLE, reason="QuantLib not installed")
class TestQuantLibComparison:
    """Compare to QuantLib's analytic Black-Scholes engine.  Tolerance: rel error < 1e-6."""

    @pytest.mark.parametrize("S,K,T,r,sigma,option_type", QL_PARAMS)
    def test_vs_quantlib(self, S, K, T, r, sigma, option_type):
        # Use the same effective T that QuantLib uses (integer day rounding)
        ql_price, T_effective = ql_european_price(S, K, T, r, sigma, option_type)
        our_price = black_scholes_price(S, K, T_effective, r, sigma, option_type)

        if ql_price > 1e-8:
            rel_err = abs(our_price - ql_price) / ql_price
            assert rel_err < 1e-6, (
                f"[{option_type}] S={S},K={K},T={T_effective:.6f},r={r},σ={sigma}: "
                f"ours={our_price:.8f}, ql={ql_price:.8f}, rel_err={rel_err:.2e}"
            )
        else:
            abs_err = abs(our_price - ql_price)
            assert abs_err < 1e-8


# ---------------------------------------------------------------------------
# Implied volatility round-trip
# ---------------------------------------------------------------------------

class TestImpliedVolatility:
    """IV solver must recover the input sigma from a BS price."""

    @pytest.mark.parametrize("sigma", [0.10, 0.15, 0.20, 0.30, 0.50])
    def test_iv_roundtrip_call(self, sigma):
        S, K, T, r = 100.0, 100.0, 1.0, 0.05
        price = black_scholes_call(S, K, T, r, sigma)
        iv, diag = implied_volatility(price, S, K, T, r, "call")
        assert abs(iv - sigma) < 1e-6, (
            f"IV roundtrip failed: input={sigma:.4f}, recovered={iv:.4f}, method={diag['method']}"
        )

    @pytest.mark.parametrize("sigma", [0.10, 0.20, 0.40])
    def test_iv_roundtrip_put(self, sigma):
        S, K, T, r = 100.0, 105.0, 0.5, 0.03
        price = black_scholes_put(S, K, T, r, sigma)
        iv, diag = implied_volatility(price, S, K, T, r, "put")
        assert abs(iv - sigma) < 1e-6, (
            f"IV roundtrip failed: input={sigma:.4f}, recovered={iv:.4f}"
        )

    def test_iv_out_of_bounds_raises(self):
        """Price below intrinsic should raise ValueError."""
        with pytest.raises(ValueError):
            implied_volatility(-1.0, 100, 100, 1.0, 0.05, "call")


# ---------------------------------------------------------------------------
# Option type dispatch
# ---------------------------------------------------------------------------

class TestPriceDispatch:
    def test_call_dispatch(self):
        C1 = black_scholes_call(100, 100, 1.0, 0.05, 0.20)
        C2 = black_scholes_price(100, 100, 1.0, 0.05, 0.20, "call")
        assert C1 == C2

    def test_put_dispatch(self):
        P1 = black_scholes_put(100, 100, 1.0, 0.05, 0.20)
        P2 = black_scholes_price(100, 100, 1.0, 0.05, 0.20, "put")
        assert P1 == P2

    def test_invalid_type(self):
        with pytest.raises(ValueError):
            black_scholes_price(100, 100, 1.0, 0.05, 0.20, "straddle")

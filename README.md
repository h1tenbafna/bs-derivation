# Black-Scholes from First Principles

A rigorous, production-quality implementation of Black-Scholes option pricing built for candidates in Risk Quant, Strats, and Derivatives Technology roles. Three independent pricing engines — closed-form, finite difference PDE, and Monte Carlo — are implemented from mathematical first principles and validated against each other on a systematic benchmark grid. The accompanying derivation document works through the full mathematical derivation from Itô's lemma to the closed-form solution.

---

## Mathematical Scope

**Closed-Form**
- European call and put pricing via the analytical Black-Scholes formula
- Implied volatility inversion via Newton-Raphson with Brent's method fallback
- Validated against QuantLib `AnalyticEuropeanEngine` for 20 parameter combinations (relative error < 1e-6)

**Finite Difference PDE**
- Explicit (FTCS): conditionally stable, CFL condition demonstrated numerically
- Implicit (BTCS): unconditionally stable, tridiagonal solve via `scipy.linalg.solve_banded`
- Crank-Nicolson: second-order accurate O(Δx² + Δt²), Thomas algorithm implemented from scratch
- Convergence study: log-log slope = **−1.987** across N = [50, 100, 200, 400, 800] (expected: −2.0)

**Monte Carlo**
- Exact log-normal step (Euler-Maruyama on log-price SDE, not naive Euler)
- Four variance estimators with empirical variance reduction factors:

  | Estimator            | VRF vs Naive MC |
  |---------------------|----------------|
  | Naive MC            | 1.0× (baseline) |
  | Antithetic Variates | **4.0×**        |
  | Control Variate     | **6.9×**        |
  | Antithetic + CV     | **56.5×**       |

**Greeks**
- Bump-and-Revalue (central differences)
- Analytical (closed-form expressions)
- Pathwise / IPA (Monte Carlo, requires payoff differentiability)
- Likelihood Ratio / Score Function (Monte Carlo, works for discontinuous payoffs)

---

## Key Results: Cross-Validation Benchmark

All three methods priced on a grid of S ∈ {80, 90, 95, 100, 105, 110, 120}, T ∈ {0.25, 0.5, 1.0}, K = 100, r = 5%, σ = 20%, using 100,000 MC paths (antithetic variates).

| S   | T    | Closed-Form | Crank-Nicolson | Monte Carlo | FD rel err | MC rel err |
|-----|------|------------|---------------|-------------|-----------|-----------|
| 80  | 0.25 | 0.056424   | 0.056899      | 0.056944    | 8.4e-03   | 9.2e-03   |
| 90  | 0.25 | 0.897522   | 0.898188      | 0.907182    | 7.4e-04   | 1.1e-02   |
| 100 | 0.25 | 4.614997   | 4.612379      | 4.620907    | 5.7e-04   | 1.3e-03   |
| 100 | 0.50 | 6.888729   | 6.886923      | 6.898496    | 2.6e-04   | 1.4e-03   |
| 100 | 1.00 | 10.450584  | 10.449365     | 10.467314   | 1.2e-04   | 1.6e-03   |
| 110 | 1.00 | 17.662954  | 17.661902     | 17.688867   | 6.0e-05   | 1.5e-03   |
| 120 | 1.00 | 26.169044  | 26.167851     | 26.196060   | 4.6e-05   | 1.0e-03   |

Full table in [`results/benchmark_results.csv`](results/benchmark_results.csv).

---

## Greeks Comparison (ATM Call, K=100, T=1yr, r=5%, σ=20%)

| Method              | Delta    | Gamma    | Vega     | Theta     | Rho      |
|--------------------|----------|----------|----------|-----------|----------|
| Bump-and-Revalue   | 0.636745 | 0.018760 | 37.5240  | −6.4169   | 53.2325  |
| Analytical         | 0.636831 | 0.018762 | 37.5240  | −6.4140   | 53.2325  |
| Pathwise MC        | 0.635805 | n/a      | n/a      | n/a       | n/a      |
| Likelihood Ratio MC| 0.629607 | n/a      | n/a      | n/a       | n/a      |

Full table in [`results/greeks_comparison.csv`](results/greeks_comparison.csv).

---

## Figures

**Crank-Nicolson Convergence (slope = −1.987 ≈ −2.0)**

![CN Convergence](results/figures/cn_convergence.png)

**Monte Carlo Convergence and Variance Reduction**

![MC Convergence](results/figures/mc_convergence.png)

**Price Comparison: All Three Methods**

![Price Comparison](results/figures/price_comparison.png)

**Greeks vs Spot Price**

![Greeks Surface](results/figures/greeks_surface.png)

---

## Repository Structure

```
bs-derivation/
├── derivation/
│   └── black_scholes_derivation.md   # Full derivation: GBM → Itô → PDE → closed-form
├── src/
│   ├── closed_form.py                # Analytical BS formula + IV solver
│   ├── finite_difference.py          # Explicit, Implicit, Crank-Nicolson
│   ├── monte_carlo.py                # MC with 4 variance reduction estimators
│   └── greeks.py                     # Greeks: bump-and-revalue, analytical, pathwise, LR
├── tests/
│   ├── test_closed_form.py           # 55 tests incl. QuantLib comparison
│   ├── test_finite_difference.py     # Stability, convergence, Thomas algorithm
│   └── test_monte_carlo.py           # Convergence, variance reduction
├── notebooks/
│   ├── 01_closed_form_and_greeks.ipynb
│   ├── 02_finite_difference_solvers.ipynb
│   ├── 03_monte_carlo_convergence.ipynb
│   └── 04_cross_validation.ipynb
└── results/
    ├── benchmark_results.csv
    ├── greeks_comparison.csv
    └── figures/
```

---

## Installation

```bash
git clone https://github.com/h1tenbafna/bs-derivation.git
cd bs-derivation
pip install -r requirements.txt
```

## Running the Code

```bash
# Run all tests (89 tests)
pytest tests/ -v

# Generate all figures and benchmark results
python results/generate_results.py

# Launch Jupyter notebooks
jupyter notebook notebooks/
```

## Method Guide

| Method | When to Use | Limitations |
|--------|------------|-------------|
| **Closed-Form** | Vanilla European options on GBM | Requires analytic solution — not available for most exotics |
| **Finite Difference** | Any PDE with known boundary conditions; accurate for American options | Grid size scales with dimensionality — impractical beyond 3 assets |
| **Monte Carlo** | High-dimensional underlyings, path-dependent exotics, basket options | Slow convergence (1/√N); variance reduction essential for production |

---

## Mathematical Derivation

The [`derivation/`](derivation/black_scholes_derivation.md) document covers:

1. **Geometric Brownian Motion** — the stock price SDE and the Itô correction
2. **Itô's Lemma** — stochastic chain rule and its application to option pricing
3. **Replicating Portfolio** — how the drift disappears and why the price is model-independent
4. **The Black-Scholes PDE** — and the no-arbitrage argument that derives it
5. **Heat Equation Reduction** — the change-of-variables that yields the closed-form
6. **Risk-Neutral Pricing** — what N(d₂) actually means (risk-neutral probability of exercise)
7. **Model Limitations** — volatility smile, jumps, discrete hedging, and term structure

---

## References

- Black, F. & Scholes, M. (1973). *The Pricing of Options and Corporate Liabilities*. Journal of Political Economy.
- Merton, R. C. (1973). *Theory of Rational Option Pricing*. Bell Journal of Economics.
- Shreve, S. E. (2004). *Stochastic Calculus for Finance II: Continuous-Time Models*. Springer.
- Hull, J. C. (2022). *Options, Futures, and Other Derivatives* (11th ed.). Pearson.
- Wilmott, P., Howison, S. & Dewynne, J. (1995). *The Mathematics of Financial Derivatives*. Cambridge.
- Glasserman, P. (2003). *Monte Carlo Methods in Financial Engineering*. Springer.

---

*Built as a portfolio piece for Risk Quant / Strats / Derivatives Technology roles.  
Author: Hiten Bafna — Senior Software Engineer, Nomura Global Markets F&O Technology.*

"""
Generate all benchmark results, Greeks comparison, and figures.

Run from the project root:
    python results/generate_results.py
"""

import sys
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# Make src importable when run from any directory
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.closed_form import black_scholes_call, black_scholes_put
from src.finite_difference import price_crank_nicolson, convergence_study_cn
from src.monte_carlo import mc_antithetic, convergence_study
from src.greeks import greeks_comparison_table, analytical_greeks

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

FIGURES_DIR = ROOT / "results" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

PLOT_STYLE = {
    "figure.dpi": 150,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 11,
}
plt.rcParams.update(PLOT_STYLE)

# Colour palette consistent across plots
COLORS = {
    "cf": "#1f77b4",
    "fd": "#ff7f0e",
    "mc": "#2ca02c",
    "anti": "#d62728",
    "cv": "#9467bd",
    "anti_cv": "#8c564b",
}


# ============================================================
# 1. Cross-validation benchmark
# ============================================================

def run_benchmark() -> pd.DataFrame:
    S_values = [80, 90, 95, 100, 105, 110, 120]
    T_values = [0.25, 0.5, 1.0]
    K, r, sigma = 100, 0.05, 0.20
    MC_PATHS = 100_000

    rows = []
    logger.info("Running cross-validation benchmark (%d combinations)...",
                len(S_values) * len(T_values))

    for T in T_values:
        for S in S_values:
            cf = black_scholes_call(S, K, T, r, sigma)
            fd_res = price_crank_nicolson(S, K, T, r, sigma, N_space=300, N_time=1000)
            mc_res = mc_antithetic(S, K, T, r, sigma, n_paths=MC_PATHS,
                                   rng=np.random.default_rng(42))

            fd_abs_err = abs(fd_res.price - cf)
            mc_abs_err = abs(mc_res.price - cf)
            fd_rel_err = fd_abs_err / cf if cf > 1e-8 else float("nan")
            mc_rel_err = mc_abs_err / cf if cf > 1e-8 else float("nan")

            rows.append({
                "S": S, "K": K, "T": T, "r": r, "sigma": sigma,
                "CF_price": round(cf, 6),
                "FD_price": round(fd_res.price, 6),
                "MC_price": round(mc_res.price, 6),
                "FD_abs_err": round(fd_abs_err, 8),
                "MC_abs_err": round(mc_abs_err, 6),
                "FD_rel_err": round(fd_rel_err, 6) if not np.isnan(fd_rel_err) else None,
                "MC_rel_err": round(mc_rel_err, 6) if not np.isnan(mc_rel_err) else None,
            })
            logger.info("  S=%3d T=%.2f: CF=%.4f FD=%.4f MC=%.4f | FD err=%.2e MC err=%.2e",
                        S, T, cf, fd_res.price, mc_res.price, fd_abs_err, mc_abs_err)

    df = pd.DataFrame(rows)
    out = ROOT / "results" / "benchmark_results.csv"
    df.to_csv(out, index=False)
    logger.info("Saved benchmark to %s", out)
    return df


def plot_price_comparison(df: pd.DataFrame) -> None:
    T_values = sorted(df["T"].unique())
    fig, axes = plt.subplots(1, len(T_values), figsize=(14, 5), sharey=False)
    fig.suptitle("European Call Price: Closed-Form vs FD vs Monte Carlo", fontsize=13)

    for ax, T in zip(axes, T_values):
        sub = df[df["T"] == T].sort_values("S")
        ax.plot(sub["S"], sub["CF_price"], "o-", color=COLORS["cf"], label="Closed-Form", zorder=3)
        ax.plot(sub["S"], sub["FD_price"], "s--", color=COLORS["fd"], label="Crank-Nicolson", alpha=0.85)
        ax.plot(sub["S"], sub["MC_price"], "^:", color=COLORS["mc"], label="Monte Carlo (AV)", alpha=0.85)
        ax.set_title(f"T = {T:.2f} yr")
        ax.set_xlabel("Spot Price S")
        ax.set_ylabel("Call Price")
        ax.axvline(100, color="grey", linewidth=0.8, linestyle="--", alpha=0.5)
        ax.legend(fontsize=9)

    plt.tight_layout()
    path = FIGURES_DIR / "price_comparison.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", path)


# ============================================================
# 2. Crank-Nicolson convergence
# ============================================================

def run_cn_convergence() -> None:
    S, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.20
    cf = black_scholes_call(S, K, T, r, sigma)

    study = convergence_study_cn(
        S, K, T, r, sigma,
        reference_price=cf,
        N_space_values=[50, 100, 200, 400, 800],
        N_time_factor=4,
    )
    logger.info("CN convergence slope: %.3f (expected ~ -2)", study["slope"])

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Crank-Nicolson Convergence Study (ATM Call, T=1yr)", fontsize=13)

    # Price convergence
    ax = axes[0]
    ax.semilogx(study["N_space"], study["prices"], "o-", color=COLORS["fd"])
    ax.axhline(cf, color=COLORS["cf"], linestyle="--", label=f"Closed-Form: {cf:.5f}")
    ax.set_xlabel("Grid Points N")
    ax.set_ylabel("CN Price")
    ax.set_title("Price vs Grid Refinement")
    ax.legend()

    # Log-log error
    ax = axes[1]
    ax.loglog(study["N_space"], study["errors"], "o-", color=COLORS["fd"], label="CN error")
    # Reference lines for 1st and 2nd order
    N = np.array(study["N_space"], dtype=float)
    ref_2nd = study["errors"][0] * (N[0] / N) ** 2
    ref_1st = study["errors"][0] * (N[0] / N) ** 1
    ax.loglog(N, ref_2nd, "k--", alpha=0.5, label="O(N⁻²) reference")
    ax.loglog(N, ref_1st, "k:", alpha=0.3, label="O(N⁻¹) reference")
    ax.set_xlabel("Grid Points N")
    ax.set_ylabel("Absolute Error |CN - CF|")
    ax.set_title(f"Log-Log Error: slope = {study['slope']:.2f}")
    ax.legend()

    plt.tight_layout()
    path = FIGURES_DIR / "cn_convergence.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", path)


# ============================================================
# 3. Monte Carlo convergence
# ============================================================

def run_mc_convergence() -> None:
    S, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.20
    cf = black_scholes_call(S, K, T, r, sigma)

    logger.info("Running MC convergence study...")
    results = convergence_study(
        S, K, T, r, sigma,
        n_paths_list=[1_000, 5_000, 10_000, 50_000, 100_000],
        seed=42,
    )

    fig = plt.figure(figsize=(14, 6))
    gs = gridspec.GridSpec(1, 2)
    ax1, ax2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    fig.suptitle("Monte Carlo Convergence: All Estimators (ATM Call, T=1yr)", fontsize=13)

    estimator_styles = {
        "naive": ("Naive MC", COLORS["cf"], "o-"),
        "antithetic": ("Antithetic Variates", COLORS["anti"], "s--"),
        "control_variate": ("Control Variate", COLORS["cv"], "^:"),
        "antithetic_control": ("Antithetic + CV", COLORS["anti_cv"], "D-."),
    }

    for name, (label, color, style) in estimator_styles.items():
        res = results[name]
        n_arr = np.array(res.n_paths_list)
        prices = np.array(res.prices)
        ses = np.array(res.std_errors)

        ax1.semilogx(n_arr, prices, style, color=color, label=label, alpha=0.85)
        ax2.loglog(n_arr, ses, style, color=color, label=label, alpha=0.85)

    ax1.axhline(cf, color="black", linestyle="--", linewidth=1.2, label=f"CF: {cf:.4f}")
    ax1.set_xlabel("Number of Paths")
    ax1.set_ylabel("Price Estimate")
    ax1.set_title("Price Convergence")
    ax1.legend(fontsize=9)

    # 1/sqrt(N) reference line
    n_ref = np.array([1_000, 100_000], dtype=float)
    se0 = results["naive"].std_errors[0]
    ax2.loglog(n_ref, se0 * np.sqrt(1_000 / n_ref), "k--", alpha=0.4, label="O(N⁻¹/²)")
    ax2.set_xlabel("Number of Paths")
    ax2.set_ylabel("Standard Error")
    ax2.set_title("Standard Error Decay")
    ax2.legend(fontsize=9)

    plt.tight_layout()
    path = FIGURES_DIR / "mc_convergence.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", path)

    # Print VRF summary
    for name in ["antithetic", "control_variate", "antithetic_control"]:
        res = results[name]
        if res.variance_reduction_ratios:
            vrf = res.variance_reduction_ratios[-1]
            logger.info("  VRF at 100k paths — %s: %.2fx", name, vrf)


# ============================================================
# 4. Greeks comparison
# ============================================================

def run_greeks_comparison() -> None:
    S, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.20
    table = greeks_comparison_table(S, K, T, r, sigma, n_paths=200_000)

    rows = []
    for method, greeks in table.items():
        row = {"Method": method}
        row.update({k: round(v, 6) if not np.isnan(v) else "n/a" for k, v in greeks.items()})
        rows.append(row)

    df = pd.DataFrame(rows)
    out = ROOT / "results" / "greeks_comparison.csv"
    df.to_csv(out, index=False)
    logger.info("Saved Greeks comparison to %s", out)
    logger.info("\n%s", df.to_string(index=False))


# ============================================================
# 5. Greeks surface plot
# ============================================================

def plot_greeks_surface() -> None:
    """Plot the five major Greeks as functions of S and sigma for a 1-year call."""
    S_range = np.linspace(60, 140, 80)
    sigma_vals = [0.10, 0.20, 0.30]
    K, T, r = 100.0, 1.0, 0.05

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    fig.suptitle("Black-Scholes Greeks vs Spot Price (European Call, K=100, T=1yr)", fontsize=13)

    greek_names = ["delta", "gamma", "vega", "theta", "rho"]
    greek_labels = ["Delta", "Gamma", "Vega", "Theta (per yr)", "Rho"]

    for idx, (name, label) in enumerate(zip(greek_names, greek_labels)):
        ax = axes[idx // 3][idx % 3]
        for sigma in sigma_vals:
            values = []
            for S in S_range:
                g = analytical_greeks(S, K, T, r, sigma)
                values.append(getattr(g, name))
            ax.plot(S_range, values, label=f"σ={sigma:.0%}")
        ax.set_title(label)
        ax.set_xlabel("Spot Price S")
        ax.axvline(K, color="grey", linestyle="--", alpha=0.4)
        ax.legend(fontsize=9)

    # Hide unused subplot
    axes[1][2].set_visible(False)
    plt.tight_layout()
    path = FIGURES_DIR / "greeks_surface.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", path)


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    logger.info("=" * 60)
    logger.info("Generating Black-Scholes benchmark results and figures")
    logger.info("=" * 60)

    df = run_benchmark()
    plot_price_comparison(df)
    run_cn_convergence()
    run_mc_convergence()
    run_greeks_comparison()
    plot_greeks_surface()

    logger.info("\nAll results generated successfully.")
    logger.info("  results/benchmark_results.csv")
    logger.info("  results/greeks_comparison.csv")
    logger.info("  results/figures/price_comparison.png")
    logger.info("  results/figures/cn_convergence.png")
    logger.info("  results/figures/mc_convergence.png")
    logger.info("  results/figures/greeks_surface.png")

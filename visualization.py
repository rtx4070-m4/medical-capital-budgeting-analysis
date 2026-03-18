"""
visualization.py
----------------
All chart generation for the da Vinci capital budgeting analysis.

Charts produced
~~~~~~~~~~~~~~~
1.  cash_flow_waterfall     — Annual free cash flows (bar)
2.  npv_profile             — NPV vs discount rate (line + IRR annotation)
3.  cumulative_dcf          — Discounted payback curve
4.  scenario_comparison     — Best/Base/Worst NPV bars
5.  monte_carlo_distribution— NPV probability density + CDF
6.  sensitivity_tornado     — Tornado chart of key drivers
7.  break_even_analysis     — Volume vs. NPV heat line
8.  revenue_cost_breakdown  — Stacked area of revenue vs. costs over time
"""

import logging
import os
from typing import Dict, Optional

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd

from src.config import COLOR_PALETTE, PLOT_STYLE, FIGURE_DPI, SCENARIO_COLORS

logger = logging.getLogger(__name__)

# Apply global style safely
try:
    plt.style.use(PLOT_STYLE)
except OSError:
    plt.style.use("seaborn-v0_8-whitegrid")


def _save_or_show(fig: plt.Figure, path: Optional[str]) -> None:
    """Helper: save figure to disk or display interactively."""
    if path:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        fig.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight")
        logger.info("Saved chart: %s", path)
    else:
        plt.show()
    plt.close(fig)


# ---------------------------------------------------------------------------
# 1. Cash Flow Waterfall
# ---------------------------------------------------------------------------

def plot_cash_flow_waterfall(
    cf_df: pd.DataFrame,
    initial_investment: float,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Waterfall bar chart of annual free cash flows including Year 0.

    Parameters
    ----------
    cf_df : pd.DataFrame
        Output of FinancialModel.generate_cash_flows().
    initial_investment : float
        Year-0 outflow (positive value; will be plotted as negative).
    save_path : str, optional
        File path to save chart. If None, displays interactively.
    """
    years = np.concatenate([[0], cf_df["year"].values])
    fcf = np.concatenate([[-initial_investment], cf_df["free_cash_flow"].values])

    colors = [
        COLOR_PALETTE["accent"] if v < 0 else COLOR_PALETTE["secondary"]
        for v in fcf
    ]

    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.bar(years, fcf / 1e6, color=colors, edgecolor="white", linewidth=0.8, width=0.7)

    ax.axhline(0, color=COLOR_PALETTE["dark"], linewidth=1.2, linestyle="--", alpha=0.6)

    for bar, val in zip(bars, fcf):
        offset = 0.02 if val >= 0 else -0.08
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() / 1e6 + offset,
            f"${val/1e6:.2f}M",
            ha="center", va="bottom", fontsize=8, fontweight="bold",
            color=COLOR_PALETTE["dark"],
        )

    ax.set_xlabel("Year", fontsize=12)
    ax.set_ylabel("Free Cash Flow ($M)", fontsize=12)
    ax.set_title("Annual Free Cash Flows — Da Vinci Surgical Robot", fontsize=14, fontweight="bold")
    ax.set_xticks(years)
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"${x:.1f}M"))

    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=COLOR_PALETTE["accent"],   label="Outflow"),
        Patch(facecolor=COLOR_PALETTE["secondary"], label="Inflow"),
    ]
    ax.legend(handles=legend_elements, loc="upper left", framealpha=0.85)
    fig.tight_layout()
    _save_or_show(fig, save_path)
    return fig


# ---------------------------------------------------------------------------
# 2. NPV Profile
# ---------------------------------------------------------------------------

def plot_npv_profile(
    cash_flows: np.ndarray,
    irr: float,
    wacc: float,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot NPV as a function of discount rate with IRR and WACC annotations.
    """
    from src.metrics import npv_vs_wacc

    rates, npvs = npv_vs_wacc(cash_flows, np.linspace(0.0, 0.40, 300))
    npvs_m = npvs / 1e6

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(rates * 100, npvs_m, color=COLOR_PALETTE["primary"], linewidth=2.5, label="NPV Profile")
    ax.fill_between(
        rates * 100, npvs_m, 0,
        where=(npvs >= 0),
        alpha=0.15, color=COLOR_PALETTE["positive"], label="NPV > 0 region",
    )
    ax.fill_between(
        rates * 100, npvs_m, 0,
        where=(npvs < 0),
        alpha=0.15, color=COLOR_PALETTE["accent"], label="NPV < 0 region",
    )
    ax.axhline(0, color=COLOR_PALETTE["dark"], linewidth=1.0, linestyle="--")

    if not np.isnan(irr):
        ax.axvline(irr * 100, color=COLOR_PALETTE["accent"], linewidth=2,
                   linestyle="--", label=f"IRR = {irr:.1%}")
        ax.annotate(
            f"IRR\n{irr:.1%}",
            xy=(irr * 100, 0), xytext=(irr * 100 + 1.5, npvs_m.max() * 0.15),
            arrowprops=dict(arrowstyle="->", color=COLOR_PALETTE["accent"]),
            fontsize=10, color=COLOR_PALETTE["accent"], fontweight="bold",
        )

    ax.axvline(wacc * 100, color=COLOR_PALETTE["neutral"], linewidth=2,
               linestyle=":", label=f"WACC = {wacc:.1%}")

    ax.set_xlabel("Discount Rate (%)", fontsize=12)
    ax.set_ylabel("NPV ($M)", fontsize=12)
    ax.set_title("NPV Profile — Sensitivity to Discount Rate", fontsize=14, fontweight="bold")
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"${x:.1f}M"))
    ax.legend(framealpha=0.85)
    fig.tight_layout()
    _save_or_show(fig, save_path)
    return fig


# ---------------------------------------------------------------------------
# 3. Cumulative Discounted Cash Flow (Payback Curve)
# ---------------------------------------------------------------------------

def plot_cumulative_dcf(
    cf_df: pd.DataFrame,
    initial_investment: float,
    dpp: float,
    wacc: float,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot cumulative discounted cash flow over the project life.
    Marks the Discounted Payback Period.
    """
    years = cf_df["year"].values
    cum_dcf = cf_df["cumulative_dcf"].values - initial_investment  # start from negative

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot([0] + list(years), [-initial_investment / 1e6] + list(cum_dcf / 1e6),
            color=COLOR_PALETTE["primary"], linewidth=2.5, marker="o", markersize=5)
    ax.fill_between(
        [0] + list(years),
        [-initial_investment / 1e6] + list(cum_dcf / 1e6),
        0,
        where=([(-initial_investment / 1e6)] + list(cum_dcf / 1e6)) >= np.zeros(len(years) + 1),
        alpha=0.2, color=COLOR_PALETTE["positive"],
    )
    ax.axhline(0, color=COLOR_PALETTE["dark"], linewidth=1.2, linestyle="--", alpha=0.7)

    if np.isfinite(dpp):
        ax.axvline(dpp, color=COLOR_PALETTE["accent"], linewidth=2,
                   linestyle="--", label=f"DPP = {dpp:.1f} yrs")
        ax.annotate(
            f"Discounted\nPayback\n{dpp:.1f} yrs",
            xy=(dpp, 0), xytext=(dpp + 0.3, cum_dcf[-1] / 1e6 * 0.3),
            arrowprops=dict(arrowstyle="->", color=COLOR_PALETTE["accent"]),
            fontsize=9, color=COLOR_PALETTE["accent"], fontweight="bold",
        )

    ax.set_xlabel("Year", fontsize=12)
    ax.set_ylabel("Cumulative DCF ($M)", fontsize=12)
    ax.set_title(
        f"Cumulative Discounted Cash Flow (WACC = {wacc:.1%})",
        fontsize=14, fontweight="bold",
    )
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"${x:.1f}M"))
    ax.legend(framealpha=0.85)
    fig.tight_layout()
    _save_or_show(fig, save_path)
    return fig


# ---------------------------------------------------------------------------
# 4. Scenario Comparison
# ---------------------------------------------------------------------------

def plot_scenario_comparison(
    scenario_metrics: Dict[str, dict],
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Side-by-side bar chart comparing NPV, IRR and PI across scenarios.
    """
    scenarios = list(scenario_metrics.keys())
    npvs = [scenario_metrics[s]["npv"] / 1e6 for s in scenarios]
    irrs = [scenario_metrics[s]["irr"] * 100
            if not np.isnan(scenario_metrics[s]["irr"]) else 0
            for s in scenarios]
    pis = [scenario_metrics[s]["profitability_index"] for s in scenarios]
    colors = [SCENARIO_COLORS.get(s, COLOR_PALETTE["primary"]) for s in scenarios]

    fig, axes = plt.subplots(1, 3, figsize=(14, 6))

    for ax, data, title, fmt in zip(
        axes,
        [npvs, irrs, pis],
        ["Net Present Value ($M)", "IRR (%)", "Profitability Index"],
        [lambda x: f"${x:.2f}M", lambda x: f"{x:.1f}%", lambda x: f"{x:.3f}"],
    ):
        bars = ax.bar(scenarios, data, color=colors, edgecolor="white", linewidth=0.8, width=0.55)
        ax.axhline(0 if "NPV" in title else (10 if "IRR" in title else 1.0),
                   color=COLOR_PALETTE["dark"], linewidth=1, linestyle="--", alpha=0.5)
        for bar, val in zip(bars, data):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + abs(max(data) - min(data)) * 0.02,
                fmt(val), ha="center", va="bottom", fontsize=9, fontweight="bold",
            )
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylabel(title, fontsize=10)

    fig.suptitle("Scenario Analysis — Best / Base / Worst Case",
                 fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    _save_or_show(fig, save_path)
    return fig


# ---------------------------------------------------------------------------
# 5. Monte Carlo Distribution
# ---------------------------------------------------------------------------

def plot_monte_carlo(
    npv_distribution: np.ndarray,
    wacc: float,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Histogram + KDE of simulated NPV distribution with risk annotations.
    """
    npv_m = npv_distribution / 1e6
    prob_positive = (npv_distribution > 0).mean()
    mean_npv = np.mean(npv_m)
    p5 = np.percentile(npv_m, 5)
    p95 = np.percentile(npv_m, 95)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), gridspec_kw={"height_ratios": [3, 1]})

    # Histogram
    n_bins = min(80, len(npv_m) // 30)
    n, bins, patches = ax1.hist(npv_m, bins=n_bins, edgecolor="white", linewidth=0.4, alpha=0.85)
    for patch, left in zip(patches, bins[:-1]):
        patch.set_facecolor(
            COLOR_PALETTE["positive"] if left >= 0 else COLOR_PALETTE["accent"]
        )

    ax1.axvline(mean_npv, color=COLOR_PALETTE["primary"], linewidth=2,
                linestyle="--", label=f"Mean NPV = ${mean_npv:.2f}M")
    ax1.axvline(p5, color=COLOR_PALETTE["neutral"], linewidth=1.5,
                linestyle=":", label=f"5th Pct = ${p5:.2f}M")
    ax1.axvline(p95, color=COLOR_PALETTE["neutral"], linewidth=1.5,
                linestyle=":", label=f"95th Pct = ${p95:.2f}M")
    ax1.axvline(0, color=COLOR_PALETTE["dark"], linewidth=1.5, linestyle="-")

    ax1.set_xlabel("NPV ($M)", fontsize=12)
    ax1.set_ylabel("Frequency", fontsize=12)
    ax1.set_title(
        f"Monte Carlo NPV Distribution (n = {len(npv_m):,} simulations)\n"
        f"P(NPV > 0) = {prob_positive:.1%}",
        fontsize=13, fontweight="bold",
    )
    ax1.xaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"${x:.1f}M"))
    ax1.legend(framealpha=0.85)

    # CDF
    sorted_npv = np.sort(npv_m)
    cdf = np.arange(1, len(sorted_npv) + 1) / len(sorted_npv)
    ax2.plot(sorted_npv, cdf * 100, color=COLOR_PALETTE["primary"], linewidth=2)
    ax2.fill_between(sorted_npv, cdf * 100, 0, alpha=0.15, color=COLOR_PALETTE["primary"])
    ax2.axvline(0, color=COLOR_PALETTE["accent"], linewidth=1.5, linestyle="--")
    ax2.set_xlabel("NPV ($M)", fontsize=11)
    ax2.set_ylabel("Cumulative %", fontsize=11)
    ax2.set_title("Cumulative Probability Distribution", fontsize=11)
    ax2.xaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"${x:.1f}M"))

    fig.tight_layout()
    _save_or_show(fig, save_path)
    return fig


# ---------------------------------------------------------------------------
# 6. Sensitivity Tornado Chart
# ---------------------------------------------------------------------------

def plot_sensitivity_tornado(
    sensitivity_df: pd.DataFrame,
    base_npv: float,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Horizontal tornado chart showing NPV sensitivity to each driver.
    """
    df = sensitivity_df.head(8).copy()
    base_m = base_npv / 1e6

    fig, ax = plt.subplots(figsize=(11, 7))

    y_pos = np.arange(len(df))
    bar_height = 0.55

    for idx, row in df.iterrows():
        lo_m = row["npv_low"] / 1e6 - base_m
        hi_m = row["npv_high"] / 1e6 - base_m
        left = min(lo_m, hi_m)
        width = abs(hi_m - lo_m)

        ax.barh(
            idx, width, left=left, height=bar_height,
            color=COLOR_PALETTE["secondary"], edgecolor="white", linewidth=0.5,
        )
        ax.text(left - 0.02, idx, f"${row['npv_low']/1e6:.2f}M",
                ha="right", va="center", fontsize=8)
        ax.text(left + width + 0.02, idx, f"${row['npv_high']/1e6:.2f}M",
                ha="left", va="center", fontsize=8)

    ax.axvline(0, color=COLOR_PALETTE["dark"], linewidth=1.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df["parameter"].values, fontsize=10)
    ax.set_xlabel("Change in NPV from Base ($M)", fontsize=12)
    ax.set_title(
        f"Sensitivity Tornado Chart (±10% change)\nBase NPV = ${base_m:.2f}M",
        fontsize=13, fontweight="bold",
    )
    ax.xaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"${x:.2f}M"))
    fig.tight_layout()
    _save_or_show(fig, save_path)
    return fig


# ---------------------------------------------------------------------------
# 7. Break-Even Analysis
# ---------------------------------------------------------------------------

def plot_break_even(
    initial_investment: float,
    revenue_per_procedure: float,
    variable_cost_per_procedure: float,
    annual_fixed_costs: float,
    wacc: float,
    project_life: int,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Show NPV as a function of annual procedure volume.
    Marks the break-even volume where NPV = 0.
    """
    from src.metrics import CapitalBudgetingMetrics

    volumes = np.arange(50, 800, 10)
    npvs = []

    for vol in volumes:
        annual_revenue = vol * revenue_per_procedure
        annual_vc = vol * variable_cost_per_procedure
        annual_fcf = annual_revenue - annual_vc - annual_fixed_costs
        cfs = np.concatenate([[-initial_investment], np.full(project_life, annual_fcf)])
        npv = CapitalBudgetingMetrics(cfs, wacc).npv()
        npvs.append(npv)

    npvs = np.array(npvs) / 1e6

    # Find approximate break-even
    sign_change = np.where(np.diff(np.sign(npvs)))[0]
    be_vol = volumes[sign_change[0]] if len(sign_change) > 0 else None

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(volumes, npvs, color=COLOR_PALETTE["primary"], linewidth=2.5)
    ax.fill_between(volumes, npvs, 0,
                    where=(npvs >= 0), alpha=0.15, color=COLOR_PALETTE["positive"])
    ax.fill_between(volumes, npvs, 0,
                    where=(npvs < 0), alpha=0.15, color=COLOR_PALETTE["accent"])
    ax.axhline(0, color=COLOR_PALETTE["dark"], linewidth=1.2, linestyle="--")

    if be_vol is not None:
        ax.axvline(be_vol, color=COLOR_PALETTE["accent"], linewidth=2,
                   linestyle="--", label=f"Break-Even ≈ {be_vol} procedures/yr")
        ax.annotate(
            f"Break-Even\n~{be_vol} procedures",
            xy=(be_vol, 0), xytext=(be_vol + 30, npvs.max() * 0.2),
            arrowprops=dict(arrowstyle="->", color=COLOR_PALETTE["accent"]),
            fontsize=10, color=COLOR_PALETTE["accent"], fontweight="bold",
        )

    ax.set_xlabel("Annual Procedure Volume", fontsize=12)
    ax.set_ylabel("NPV ($M)", fontsize=12)
    ax.set_title("Break-Even Analysis — NPV vs Annual Procedure Volume",
                 fontsize=13, fontweight="bold")
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"${x:.1f}M"))
    ax.legend(framealpha=0.85)
    fig.tight_layout()
    _save_or_show(fig, save_path)
    return fig


# ---------------------------------------------------------------------------
# 8. Revenue & Cost Stacked Area
# ---------------------------------------------------------------------------

def plot_revenue_cost_breakdown(
    cf_df: pd.DataFrame,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Stacked area chart showing revenue composition vs. cost structure.
    """
    years = cf_df["year"].values
    revenue = cf_df["gross_revenue"].values / 1e6
    total_opex = cf_df["total_opex"].values / 1e6
    ebitda = cf_df["ebitda"].values / 1e6

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.fill_between(years, 0, revenue, alpha=0.35,
                    color=COLOR_PALETTE["positive"], label="Gross Revenue")
    ax.fill_between(years, 0, total_opex, alpha=0.55,
                    color=COLOR_PALETTE["accent"], label="Total OpEx")
    ax.plot(years, revenue, color=COLOR_PALETTE["positive"], linewidth=2)
    ax.plot(years, total_opex, color=COLOR_PALETTE["accent"], linewidth=2)
    ax.plot(years, ebitda, color=COLOR_PALETTE["primary"], linewidth=2.5,
            linestyle="--", label="EBITDA", marker="o", markersize=4)

    ax.set_xlabel("Year", fontsize=12)
    ax.set_ylabel("$M", fontsize=12)
    ax.set_title("Revenue vs. Cost Structure Over Project Life", fontsize=13, fontweight="bold")
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"${x:.1f}M"))
    ax.legend(framealpha=0.85)
    ax.set_xticks(years)
    fig.tight_layout()
    _save_or_show(fig, save_path)
    return fig

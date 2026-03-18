"""
main.py
-------
CLI entry point for the da Vinci Surgical Robot capital budgeting analysis.

Usage
-----
    python -m src.main --input data/assumptions.csv
    python -m src.main --input data/assumptions.csv --wacc 0.10
    python -m src.main --input data/assumptions.csv --save-plots --output-dir results/
    python -m src.main --input data/assumptions.csv --mode monte_carlo
    python -m src.main --input data/assumptions.csv --mode full --save-plots
"""

import argparse
import logging
import os
import sys
from typing import Optional

import numpy as np

from src.config import SECTION_LINE, SUBSECTION_LINE, DEFAULT_OUTPUT_DIR
from src.data_loader import DataLoader, DataValidationError
from src.financial_model import FinancialModel
from src.metrics import CapitalBudgetingMetrics, break_even_procedures

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# CLI argument parsing
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="davinci-analyze",
        description=(
            "Capital Budgeting Analysis — Da Vinci Surgical Robot\n"
            "Computes NPV, IRR, Payback Period, Monte Carlo simulation,\n"
            "and Scenario Analysis from a CSV assumptions file."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--input", "-i",
        type=str,
        default="data/assumptions.csv",
        help="Path to assumptions CSV file (default: data/assumptions.csv)",
    )
    parser.add_argument(
        "--wacc",
        type=float,
        default=None,
        help="Override WACC from CSV (e.g., 0.10 for 10%%)",
    )
    parser.add_argument(
        "--mode",
        choices=["full", "metrics", "monte_carlo", "scenarios", "sensitivity"],
        default="full",
        help="Analysis mode (default: full)",
    )
    parser.add_argument(
        "--save-plots",
        action="store_true",
        default=False,
        help="Save all charts to --output-dir (default: display interactively)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory for saved charts (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--no-monte-carlo",
        action="store_true",
        default=False,
        help="Skip Monte Carlo simulation (faster run)",
    )
    parser.add_argument(
        "--quiet", "-q",
        action="store_true",
        default=False,
        help="Suppress progress bars",
    )
    return parser


# ---------------------------------------------------------------------------
# Report printing utilities
# ---------------------------------------------------------------------------

def _fmt_currency(val: float) -> str:
    if abs(val) >= 1e6:
        return f"${val/1e6:,.3f}M"
    return f"${val:,.0f}"


def _fmt_pct(val: float) -> str:
    if np.isnan(val):
        return "N/A"
    return f"{val:.2%}"


def print_header() -> None:
    print("\n" + SECTION_LINE)
    print("   Da Vinci Surgical Robot — Capital Budgeting Analysis")
    print("   Production-Grade Financial Model | Python 3.10+")
    print(SECTION_LINE)


def print_parameters(params) -> None:
    print("\n📋  MODEL ASSUMPTIONS")
    print(SUBSECTION_LINE)
    print(f"  Initial Investment:        {_fmt_currency(params.initial_investment)}")
    print(f"  Project Life:              {params.project_life} years")
    print(f"  WACC (Hurdle Rate):        {params.wacc:.2%}")
    print(f"  Tax Rate:                  {params.tax_rate:.2%}")
    print(f"  Salvage Value:             {_fmt_currency(params.salvage_value)}")
    print(f"  Year-1 Procedures:         {params.annual_procedures_year1:,.0f}")
    print(f"  Procedure Volume Growth:   {params.procedure_volume_growth:.2%}/yr")
    print(f"  Revenue / Procedure:       {_fmt_currency(params.revenue_per_procedure)}")
    print(f"  Revenue Growth Rate:       {params.revenue_growth_rate:.2%}/yr")
    print(f"  Variable Cost / Procedure: {_fmt_currency(params.variable_cost_per_procedure)}")
    print(f"  Annual Service Contract:   {_fmt_currency(params.annual_service_contract)}")
    print(SUBSECTION_LINE)


def print_cash_flow_table(cf_df) -> None:
    print("\n📊  ANNUAL CASH FLOW PROJECTIONS")
    print(SUBSECTION_LINE)
    header = f"{'Year':>4} {'Procedures':>12} {'Revenue':>14} {'OpEx':>14} {'EBITDA':>12} {'Dep':>10} {'NOPAT':>12} {'FCF':>14}"
    print(header)
    print("-" * len(header))
    for _, row in cf_df.iterrows():
        print(
            f"{int(row['year']):>4} "
            f"{row['procedures']:>12,.0f} "
            f"{_fmt_currency(row['gross_revenue']):>14} "
            f"{_fmt_currency(row['total_opex']):>14} "
            f"{_fmt_currency(row['ebitda']):>12} "
            f"{_fmt_currency(row['depreciation']):>10} "
            f"{_fmt_currency(row['nopat']):>12} "
            f"{_fmt_currency(row['free_cash_flow']):>14}"
        )
    print(SUBSECTION_LINE)


def print_metrics(metrics_summary: dict, initial_investment: float) -> None:
    m = metrics_summary
    npv = m["npv"]
    irr = m["irr"]
    pp = m["payback_period"]
    dpp = m["discounted_payback_period"]
    pi = m["profitability_index"]

    print("\n🎯  CAPITAL BUDGETING DECISION METRICS")
    print(SUBSECTION_LINE)
    print(f"  Net Present Value (NPV):          {_fmt_currency(npv):<18}  {'✅ Accept' if npv > 0 else '❌ Reject'}")
    print(f"  Internal Rate of Return (IRR):    {_fmt_pct(irr):<18}  {'✅ Accept' if not np.isnan(irr) and irr > m['wacc'] else '❌ Reject'}")
    print(f"  WACC (Hurdle Rate):               {_fmt_pct(m['wacc']):<18}")
    print(f"  IRR Spread (IRR - WACC):          {_fmt_pct(irr - m['wacc']) if not np.isnan(irr) else 'N/A':<18}")
    print(f"  Payback Period:                   {pp:.2f} years")
    print(f"  Discounted Payback Period:        {dpp:.2f} years" if np.isfinite(dpp) else "  Discounted Payback Period:        Never recovered")
    print(f"  Profitability Index:              {pi:.4f}              {'✅ Accept' if pi > 1.0 else '❌ Reject'}")
    print(f"  PV of Future Cash Flows:          {_fmt_currency(m['present_value'])}")
    print(SUBSECTION_LINE)

    if npv > 0 and (not np.isnan(irr)) and irr > m["wacc"] and pi > 1.0:
        print("\n  🟢 OVERALL RECOMMENDATION: INVEST — all metrics indicate value creation.")
    elif npv < 0 or pi < 1.0:
        print("\n  🔴 OVERALL RECOMMENDATION: DO NOT INVEST — negative NPV / PI < 1.")
    else:
        print("\n  🟡 BORDERLINE: Further analysis and risk review recommended.")
    print()


def print_scenario_table(scenario_metrics: dict) -> None:
    print("\n📈  SCENARIO ANALYSIS")
    print(SUBSECTION_LINE)
    header = f"{'Scenario':<15} {'NPV':>16} {'IRR':>10} {'PI':>10} {'Payback':>12}"
    print(header)
    print("-" * len(header))
    for name, m in scenario_metrics.items():
        print(
            f"{name:<15} "
            f"{_fmt_currency(m['npv']):>16} "
            f"{_fmt_pct(m['irr']):>10} "
            f"{m['profitability_index']:>10.3f} "
            f"{m['payback_period']:>10.2f} yr"
        )
    print(SUBSECTION_LINE)


def print_monte_carlo_summary(npv_dist: np.ndarray) -> None:
    npv_m = npv_dist / 1e6
    print("\n🎲  MONTE CARLO SIMULATION RESULTS")
    print(SUBSECTION_LINE)
    print(f"  Simulations Run:              {len(npv_m):,}")
    print(f"  Mean NPV:                     {_fmt_currency(npv_m.mean() * 1e6)}")
    print(f"  Std Dev NPV:                  {_fmt_currency(npv_m.std() * 1e6)}")
    print(f"  Minimum NPV:                  {_fmt_currency(npv_m.min() * 1e6)}")
    print(f"  Maximum NPV:                  {_fmt_currency(npv_m.max() * 1e6)}")
    print(f"  5th Percentile NPV:           {_fmt_currency(np.percentile(npv_m, 5) * 1e6)}")
    print(f"  25th Percentile NPV:          {_fmt_currency(np.percentile(npv_m, 25) * 1e6)}")
    print(f"  Median NPV:                   {_fmt_currency(np.median(npv_m) * 1e6)}")
    print(f"  75th Percentile NPV:          {_fmt_currency(np.percentile(npv_m, 75) * 1e6)}")
    print(f"  95th Percentile NPV:          {_fmt_currency(np.percentile(npv_m, 95) * 1e6)}")
    print(f"  P(NPV > 0):                   {(npv_m > 0).mean():.1%}")
    print(SUBSECTION_LINE)


# ---------------------------------------------------------------------------
# Main analysis orchestrator
# ---------------------------------------------------------------------------

def run_analysis(
    input_path: str,
    wacc_override: Optional[float] = None,
    mode: str = "full",
    save_plots: bool = False,
    output_dir: str = DEFAULT_OUTPUT_DIR,
    run_monte_carlo: bool = True,
    verbose: bool = True,
) -> dict:
    """
    Run the full capital budgeting analysis pipeline.

    Parameters
    ----------
    input_path : str
        Path to assumptions CSV.
    wacc_override : float, optional
        Override WACC from CSV.
    mode : str
        Analysis scope.
    save_plots : bool
        Whether to save charts to disk.
    output_dir : str
        Directory for chart files.
    run_monte_carlo : bool
        Whether to run Monte Carlo simulation.
    verbose : bool
        Show progress bars.

    Returns
    -------
    dict
        Results dictionary with metrics, scenarios, and distributions.
    """
    print_header()

    # --- 1. Load data ---
    logger.info("Loading assumptions from '%s'", input_path)
    try:
        loader = DataLoader(input_path)
        params = loader.load()
    except (FileNotFoundError, DataValidationError) as exc:
        logger.error("Data loading failed: %s", exc)
        sys.exit(1)

    if wacc_override is not None:
        logger.info("Overriding WACC: %.4f → %.4f", params.wacc, wacc_override)
        params.wacc = wacc_override

    print_parameters(params)

    # --- 2. Build model ---
    model = FinancialModel(params)
    cf_df = model.generate_cash_flows()
    print_cash_flow_table(cf_df)

    # --- 3. Compute metrics ---
    cash_flows = np.concatenate([
        [-params.initial_investment],
        cf_df["free_cash_flow"].values,
    ])
    metrics = CapitalBudgetingMetrics(cash_flows, params.wacc)
    summary = metrics.summary()
    print_metrics(summary, params.initial_investment)

    # --- 4. Break-even ---
    total_fixed = (params.annual_service_contract + params.fixed_overhead
                   + params.marketing_cost_year1)
    be_vol = break_even_procedures(
        params.initial_investment,
        params.revenue_per_procedure,
        params.variable_cost_per_procedure,
        total_fixed,
    )
    print(f"\n📐  BREAK-EVEN ANALYSIS")
    print(SUBSECTION_LINE)
    print(f"  Break-Even Procedure Volume:  ~{be_vol:.0f} procedures/year")
    print(f"  Year-1 Planned Volume:         {params.annual_procedures_year1:.0f} procedures/year")
    margin = params.annual_procedures_year1 - be_vol
    print(f"  Safety Margin:                {'▲' if margin > 0 else '▼'} {abs(margin):.0f} procedures ({margin/be_vol:.1%})")
    print(SUBSECTION_LINE)

    # --- 5. Scenario analysis ---
    scenario_dfs = model.scenario_cash_flows()
    scenario_metrics = {}
    for name, sdf in scenario_dfs.items():
        scf = np.concatenate([[-params.initial_investment], sdf["free_cash_flow"].values])
        sm = CapitalBudgetingMetrics(scf, params.wacc)
        scenario_metrics[name] = sm.summary()
    print_scenario_table(scenario_metrics)

    # --- 6. Sensitivity analysis ---
    print("\n🌪️   SENSITIVITY ANALYSIS (±10% per driver)")
    print(SUBSECTION_LINE)
    sensitivity_df = model.sensitivity_analysis(delta=0.10)
    base_npv = summary["npv"]
    print(f"  {'Driver':<35} {'NPV Low':>16} {'NPV High':>16} {'Range':>14}")
    print("  " + "-" * 83)
    for _, row in sensitivity_df.iterrows():
        print(
            f"  {row['parameter']:<35} "
            f"{_fmt_currency(row['npv_low']):>16} "
            f"{_fmt_currency(row['npv_high']):>16} "
            f"{_fmt_currency(row['npv_range']):>14}"
        )
    print(SUBSECTION_LINE)

    # --- 7. Monte Carlo ---
    npv_dist = irr_dist = None
    if run_monte_carlo and mode in ("full", "monte_carlo"):
        logger.info("Starting Monte Carlo simulation (%d iterations)...", params.simulation_iterations)
        npv_dist, irr_dist = model.monte_carlo(verbose=verbose)
        print_monte_carlo_summary(npv_dist)

    # --- 8. Visualizations ---
    if save_plots or mode == "full":
        os.makedirs(output_dir, exist_ok=True)
        logger.info("Generating visualizations...")
        from src.visualization import (
            plot_cash_flow_waterfall,
            plot_npv_profile,
            plot_cumulative_dcf,
            plot_scenario_comparison,
            plot_monte_carlo,
            plot_sensitivity_tornado,
            plot_break_even,
            plot_revenue_cost_breakdown,
        )

        def _path(name):
            return os.path.join(output_dir, name) if save_plots else None

        plot_cash_flow_waterfall(cf_df, params.initial_investment, _path("cash_flow_waterfall.png"))
        plot_npv_profile(cash_flows, summary["irr"], params.wacc, _path("npv_profile.png"))
        plot_cumulative_dcf(cf_df, params.initial_investment, summary["discounted_payback_period"], params.wacc, _path("payback_cumulative.png"))
        plot_scenario_comparison(scenario_metrics, _path("scenario_comparison.png"))
        plot_sensitivity_tornado(sensitivity_df, base_npv, _path("sensitivity_tornado.png"))
        plot_break_even(
            params.initial_investment,
            params.revenue_per_procedure,
            params.variable_cost_per_procedure,
            total_fixed,
            params.wacc,
            params.project_life,
            _path("break_even_analysis.png"),
        )
        plot_revenue_cost_breakdown(cf_df, _path("revenue_cost_breakdown.png"))

        if npv_dist is not None:
            plot_monte_carlo(npv_dist, params.wacc, _path("monte_carlo_distribution.png"))

        if save_plots:
            print(f"\n  ✅  All charts saved to '{output_dir}/'")

    print("\n" + SECTION_LINE)
    print("  Analysis complete.")
    print(SECTION_LINE + "\n")

    return {
        "params":            params,
        "cash_flows_df":     cf_df,
        "metrics":           summary,
        "scenario_metrics":  scenario_metrics,
        "sensitivity_df":    sensitivity_df,
        "npv_distribution":  npv_dist,
        "irr_distribution":  irr_dist,
    }


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    run_analysis(
        input_path=args.input,
        wacc_override=args.wacc,
        mode=args.mode,
        save_plots=args.save_plots,
        output_dir=args.output_dir,
        run_monte_carlo=not args.no_monte_carlo,
        verbose=not args.quiet,
    )


if __name__ == "__main__":
    main()

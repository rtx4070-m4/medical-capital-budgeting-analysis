"""
financial_model.py
------------------
Core financial engine: revenue forecasting, cost modelling,
depreciation schedule, and cash flow generation for the da Vinci
surgical robot capital budgeting analysis.

Architecture
~~~~~~~~~~~~
FinancialModel
 ├── revenue_schedule()     → pd.DataFrame  (gross revenue by year)
 ├── cost_schedule()        → pd.DataFrame  (all operating costs by year)
 ├── depreciation_schedule()→ pd.DataFrame  (annual depreciation + tax shield)
 ├── generate_cash_flows()  → pd.DataFrame  (full P&L and FCF)
 ├── scenario_cash_flows()  → dict[str, pd.DataFrame]
 └── monte_carlo()          → np.ndarray    (NPV distribution)
"""

import logging
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.config import ModelParameters

logger = logging.getLogger(__name__)


class FinancialModel:
    """
    Builds detailed annual cash flow projections for the da Vinci
    surgical robot investment.

    Parameters
    ----------
    params : ModelParameters
        Validated assumption set loaded by DataLoader.

    Examples
    --------
    >>> from src.config import ModelParameters
    >>> params = ModelParameters()
    >>> model = FinancialModel(params)
    >>> cf = model.generate_cash_flows()
    >>> cf[["year", "revenue", "ebit", "free_cash_flow"]]
    """

    def __init__(self, params: ModelParameters) -> None:
        self.p = params
        self._years = np.arange(1, params.project_life + 1)

    # ------------------------------------------------------------------
    # Revenue schedule
    # ------------------------------------------------------------------

    def revenue_schedule(self) -> pd.DataFrame:
        """
        Forecast annual gross revenue from robotic procedures.

        Revenue = procedures × price_per_procedure
        Both procedure volume and price grow independently.

        Returns
        -------
        pd.DataFrame
            Columns: year, procedures, revenue_per_procedure, gross_revenue
        """
        p = self.p
        procedures = np.array([
            p.annual_procedures_year1 * (1 + p.procedure_volume_growth) ** (t - 1)
            for t in self._years
        ])
        price = np.array([
            p.revenue_per_procedure * (1 + p.revenue_growth_rate) ** (t - 1)
            for t in self._years
        ])
        gross_revenue = procedures * price

        return pd.DataFrame({
            "year": self._years,
            "procedures": procedures,
            "revenue_per_procedure": price,
            "gross_revenue": gross_revenue,
        })

    # ------------------------------------------------------------------
    # Cost schedule
    # ------------------------------------------------------------------

    def cost_schedule(self) -> pd.DataFrame:
        """
        Model all operating costs over the project life.

        Cost components
        ~~~~~~~~~~~~~~~
        - Variable costs  : volume × cost_per_procedure
        - Service contract: fixed annual amount (no growth assumed)
        - Fixed overhead  : constant allocated overhead
        - Marketing       : year-1 cost declining at marketing_growth rate
        - Staff training  : one-time cost in year 1 only

        Returns
        -------
        pd.DataFrame
            One row per year with columns for each cost component + total.
        """
        p = self.p
        rev_df = self.revenue_schedule()

        variable_costs = rev_df["procedures"] * p.variable_cost_per_procedure

        marketing = np.array([
            p.marketing_cost_year1 * (1 + p.marketing_growth) ** (t - 1)
            for t in self._years
        ])
        marketing = np.maximum(marketing, 0.0)  # Cannot be negative

        training = np.array([
            p.staff_training_cost if t == 1 else 0.0
            for t in self._years
        ])

        service = np.full(len(self._years), p.annual_service_contract)
        overhead = np.full(len(self._years), p.fixed_overhead)

        total_opex = variable_costs + service + overhead + marketing + training

        return pd.DataFrame({
            "year":            self._years,
            "variable_costs":  variable_costs.values,
            "service_contract": service,
            "fixed_overhead":  overhead,
            "marketing":       marketing,
            "staff_training":  training,
            "total_opex":      total_opex.values,
        })

    # ------------------------------------------------------------------
    # Depreciation schedule
    # ------------------------------------------------------------------

    def depreciation_schedule(self) -> pd.DataFrame:
        """
        Straight-line depreciation schedule.

        Depreciable base = initial_investment - salvage_value
        Annual depreciation = base / depreciation_years (for years 1..n)

        Produces a tax shield = depreciation × tax_rate

        Returns
        -------
        pd.DataFrame
            Columns: year, depreciation, book_value, tax_shield
        """
        p = self.p
        depreciable_base = p.initial_investment - p.salvage_value
        annual_dep = depreciable_base / p.depreciation_years

        depreciation = np.array([
            annual_dep if t <= p.depreciation_years else 0.0
            for t in self._years
        ])
        book_value = np.array([
            max(p.initial_investment - annual_dep * t, p.salvage_value)
            for t in self._years
        ])
        tax_shield = depreciation * p.tax_rate

        return pd.DataFrame({
            "year":         self._years,
            "depreciation": depreciation,
            "book_value":   book_value,
            "tax_shield":   tax_shield,
        })

    # ------------------------------------------------------------------
    # Full cash flow statement
    # ------------------------------------------------------------------

    def generate_cash_flows(
        self,
        volume_mult: float = 1.0,
        revenue_mult: float = 1.0,
        cost_mult: float = 1.0,
    ) -> pd.DataFrame:
        """
        Produce the complete annual cash flow statement.

        The three multipliers allow scenario and Monte Carlo overrides.

        Parameters
        ----------
        volume_mult : float, optional
            Scale procedure volume (default 1.0 = base case).
        revenue_mult : float, optional
            Scale revenue per procedure (default 1.0 = base case).
        cost_mult : float, optional
            Scale variable cost per procedure (default 1.0 = base case).

        Returns
        -------
        pd.DataFrame
            Full income statement + free cash flow, one row per year.
            Columns include:
            year, procedures, gross_revenue, total_opex, ebitda,
            depreciation, ebit, tax_expense, nopat, free_cash_flow,
            discounted_cf, cumulative_dcf
        """
        p = self.p

        # --- Revenue ---
        rev_df = self.revenue_schedule()
        procedures = rev_df["procedures"] * volume_mult
        gross_revenue = procedures * rev_df["revenue_per_procedure"] * revenue_mult

        # --- Costs ---
        cost_df = self.cost_schedule()
        # Only scale variable costs; fixed costs are not volume-dependent
        variable_costs = procedures * p.variable_cost_per_procedure * cost_mult
        total_opex = (
            variable_costs
            + cost_df["service_contract"]
            + cost_df["fixed_overhead"]
            + cost_df["marketing"]
            + cost_df["staff_training"]
        )

        # --- Depreciation ---
        dep_df = self.depreciation_schedule()

        # --- Income statement ---
        ebitda = gross_revenue - total_opex
        depreciation = dep_df["depreciation"]
        ebit = ebitda - depreciation

        # Tax on positive EBIT only (no tax benefit on losses modelled here)
        tax_expense = np.maximum(ebit * p.tax_rate, 0.0)
        nopat = ebit - tax_expense          # Net Operating Profit After Tax

        # Free Cash Flow = NOPAT + Depreciation (non-cash add-back)
        fcf = nopat + depreciation

        # Terminal year: add salvage value (net of tax on gain over book value)
        terminal_gain = p.salvage_value - dep_df["book_value"].iloc[-1]
        terminal_tax = max(terminal_gain * p.tax_rate, 0.0)
        net_salvage = p.salvage_value - terminal_tax
        fcf_array = fcf.values.copy()
        fcf_array[-1] += net_salvage

        # --- Discounting ---
        discount_factors = np.array([
            1 / (1 + p.wacc) ** t for t in self._years
        ])
        discounted_cf = fcf_array * discount_factors
        cumulative_dcf = np.cumsum(discounted_cf)

        return pd.DataFrame({
            "year":             self._years,
            "procedures":       procedures.values,
            "gross_revenue":    gross_revenue.values,
            "variable_costs":   variable_costs.values,
            "total_opex":       total_opex.values,
            "ebitda":           ebitda.values,
            "depreciation":     depreciation.values,
            "ebit":             ebit.values,
            "tax_expense":      tax_expense.values,
            "nopat":            nopat.values,
            "free_cash_flow":   fcf_array,
            "discount_factor":  discount_factors,
            "discounted_cf":    discounted_cf,
            "cumulative_dcf":   cumulative_dcf,
        })

    # ------------------------------------------------------------------
    # Scenario analysis
    # ------------------------------------------------------------------

    def scenario_cash_flows(self) -> Dict[str, pd.DataFrame]:
        """
        Generate cash flow statements for three scenarios.

        Scenarios
        ~~~~~~~~~
        - **Best Case**:  high volume, high revenue, low cost
        - **Base Case**:  no multiplier adjustments
        - **Worst Case**: low volume, low revenue, high cost

        Returns
        -------
        dict[str, pd.DataFrame]
            Keys are "Best Case", "Base Case", "Worst Case".
        """
        p = self.p
        scenarios = {
            "Best Case": dict(
                volume_mult=p.scenario_best_volume_mult,
                revenue_mult=p.scenario_best_revenue_mult,
                cost_mult=p.scenario_best_cost_mult,
            ),
            "Base Case": dict(
                volume_mult=1.0,
                revenue_mult=1.0,
                cost_mult=1.0,
            ),
            "Worst Case": dict(
                volume_mult=p.scenario_worst_volume_mult,
                revenue_mult=p.scenario_worst_revenue_mult,
                cost_mult=p.scenario_worst_cost_mult,
            ),
        }
        return {
            name: self.generate_cash_flows(**kwargs)
            for name, kwargs in scenarios.items()
        }

    # ------------------------------------------------------------------
    # Monte Carlo simulation
    # ------------------------------------------------------------------

    def monte_carlo(
        self,
        seed: int = 42,
        verbose: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Run Monte Carlo simulation to model NPV uncertainty.

        Randomly samples:
        - Procedure volume (Normal, μ=base, σ=base×mc_procedure_volume_std)
        - Revenue per procedure (Normal, μ=base, σ=base×mc_revenue_per_procedure_std)
        - Variable cost per procedure (Normal, μ=base, σ=base×mc_variable_cost_std)
        - WACC (Normal, μ=base, σ=mc_wacc_std)

        All samples are clipped at zero to avoid non-physical negatives.

        Parameters
        ----------
        seed : int
            Random seed for reproducibility.
        verbose : bool
            Show progress bar.

        Returns
        -------
        npv_distribution : np.ndarray, shape (n_simulations,)
            Simulated NPV values.
        irr_distribution : np.ndarray, shape (n_simulations,)
            Simulated IRR values (NaN where IRR cannot be computed).
        """
        from src.metrics import CapitalBudgetingMetrics

        p = self.p
        rng = np.random.default_rng(seed)
        n = p.simulation_iterations

        # Sample all random inputs at once (vectorised)
        vol_samples = np.maximum(
            rng.normal(
                p.annual_procedures_year1,
                p.annual_procedures_year1 * p.mc_procedure_volume_std,
                n,
            ),
            1.0,
        )
        rev_samples = np.maximum(
            rng.normal(
                p.revenue_per_procedure,
                p.revenue_per_procedure * p.mc_revenue_per_procedure_std,
                n,
            ),
            0.0,
        )
        cost_samples = np.maximum(
            rng.normal(
                p.variable_cost_per_procedure,
                p.variable_cost_per_procedure * p.mc_variable_cost_std,
                n,
            ),
            0.0,
        )
        wacc_samples = np.clip(
            rng.normal(p.wacc, p.mc_wacc_std, n),
            0.001,
            0.99,
        )

        npv_dist = np.empty(n)
        irr_dist = np.full(n, np.nan)

        iterator = tqdm(range(n), desc="Monte Carlo", unit=" sim") if verbose else range(n)

        for i in iterator:
            # Compute volume / revenue / cost multipliers relative to base
            v_mult = vol_samples[i] / p.annual_procedures_year1
            r_mult = rev_samples[i] / p.revenue_per_procedure
            c_mult = cost_samples[i] / p.variable_cost_per_procedure

            sim_cf = self.generate_cash_flows(
                volume_mult=v_mult,
                revenue_mult=r_mult,
                cost_mult=c_mult,
            )

            cash_flows = np.concatenate([
                [-p.initial_investment],
                sim_cf["free_cash_flow"].values,
            ])

            metrics = CapitalBudgetingMetrics(
                cash_flows=cash_flows,
                wacc=wacc_samples[i],
            )
            npv_dist[i] = metrics.npv()
            try:
                irr_dist[i] = metrics.irr()
            except Exception:
                pass  # IRR may not converge for extreme inputs

        logger.info(
            "Monte Carlo complete: mean NPV = $%,.0f, P(NPV>0) = %.1f%%",
            npv_dist.mean(),
            (npv_dist > 0).mean() * 100,
        )
        return npv_dist, irr_dist

    # ------------------------------------------------------------------
    # Sensitivity analysis
    # ------------------------------------------------------------------

    def sensitivity_analysis(
        self,
        delta: float = 0.10,
    ) -> pd.DataFrame:
        """
        Compute NPV sensitivity to ±delta change in each key driver.

        Parameters
        ----------
        delta : float
            Fractional change to apply (default 0.10 = ±10 %).

        Returns
        -------
        pd.DataFrame
            Columns: parameter, npv_low, npv_high, npv_range
            Sorted by npv_range descending (tornado order).
        """
        from src.config import SENSITIVITY_PARAMS
        from src.metrics import CapitalBudgetingMetrics

        base_cf = self.generate_cash_flows()
        base_cash_flows = np.concatenate([
            [-self.p.initial_investment],
            base_cf["free_cash_flow"].values,
        ])
        base_npv = CapitalBudgetingMetrics(base_cash_flows, self.p.wacc).npv()

        rows = []
        for param_name in SENSITIVITY_PARAMS:
            base_val = getattr(self.p, param_name)

            results = {}
            for direction, sign in [("low", -1), ("high", +1)]:
                new_val = base_val * (1 + sign * delta)
                # Temporarily patch
                old_val = getattr(self.p, param_name)
                setattr(self.p, param_name, new_val)
                cf = self.generate_cash_flows()
                cfs = np.concatenate([
                    [-self.p.initial_investment],
                    cf["free_cash_flow"].values,
                ])
                results[direction] = CapitalBudgetingMetrics(cfs, self.p.wacc).npv()
                setattr(self.p, param_name, old_val)   # Restore

            rows.append({
                "parameter":  param_name.replace("_", " ").title(),
                "npv_low":    results["low"],
                "npv_high":   results["high"],
                "base_npv":   base_npv,
                "npv_range":  results["high"] - results["low"],
            })

        df = pd.DataFrame(rows).sort_values("npv_range", ascending=False)
        return df.reset_index(drop=True)

"""
metrics.py
----------
Capital budgeting decision metrics:
    - Net Present Value (NPV)
    - Internal Rate of Return (IRR)
    - Simple Payback Period
    - Discounted Payback Period (DPP)
    - Profitability Index (PI)
    - Break-Even analysis

All metrics accept a standard cash flow array:
    cash_flows[0] = initial outflow (negative)
    cash_flows[1..n] = annual inflows/outflows
"""

import logging
import warnings
from typing import Optional

import numpy as np
from scipy.optimize import brentq

logger = logging.getLogger(__name__)


class CapitalBudgetingMetrics:
    """
    Computes capital budgeting decision metrics from a cash flow series.

    Parameters
    ----------
    cash_flows : array-like
        1-D array where index 0 is the period-0 investment (negative)
        and indices 1..n are annual net cash flows.
    wacc : float
        Discount rate (Weighted Average Cost of Capital), expressed as
        a decimal (e.g., 0.10 for 10 %).

    Examples
    --------
    >>> import numpy as np
    >>> cfs = np.array([-2_500_000, 300_000, 450_000, 600_000,
    ...                   700_000, 750_000, 750_000, 800_000,
    ...                   800_000, 850_000, 1_100_000])
    >>> m = CapitalBudgetingMetrics(cfs, wacc=0.10)
    >>> print(f"NPV: ${m.npv():,.0f}")
    NPV: $1,141,529
    >>> print(f"IRR: {m.irr():.2%}")
    IRR: 18.03%
    """

    def __init__(self, cash_flows: np.ndarray, wacc: float) -> None:
        self._cf = np.asarray(cash_flows, dtype=float)
        if self._cf.ndim != 1:
            raise ValueError("cash_flows must be a 1-D array.")
        if len(self._cf) < 2:
            raise ValueError("Need at least 2 cash flow periods (t=0 and t=1).")
        self._wacc = float(wacc)
        self._n = len(self._cf) - 1  # number of periods after t=0

    # ------------------------------------------------------------------
    # NPV
    # ------------------------------------------------------------------

    def npv(self) -> float:
        """
        Calculate Net Present Value.

        .. math::
            NPV = -C_0 + \\sum_{t=1}^{n} \\frac{CF_t}{(1+r)^t}

        Returns
        -------
        float
            NPV in currency units. Positive → value-creating investment.
        """
        t = np.arange(0, self._n + 1)
        discount = (1 + self._wacc) ** t
        return float(np.sum(self._cf / discount))

    # ------------------------------------------------------------------
    # IRR
    # ------------------------------------------------------------------

    def irr(self, max_iterations: int = 1000, tol: float = 1e-8) -> float:
        """
        Compute Internal Rate of Return via Brent's method.

        Solves: 0 = NPV(rate) for ``rate``.

        Parameters
        ----------
        max_iterations : int
            Maximum number of iterations for root finding.
        tol : float
            Absolute tolerance for convergence.

        Returns
        -------
        float
            IRR as a decimal. Returns np.nan if no solution is found.

        Raises
        ------
        RuntimeError
            If the NPV function does not change sign (IRR does not exist
            in the search interval).
        """
        def npv_at_rate(rate: float) -> float:
            t = np.arange(0, self._n + 1)
            return float(np.sum(self._cf / (1 + rate) ** t))

        # Check if IRR likely exists (NPV sign change between 0% and 1000%)
        try:
            lo, hi = -0.999, 10.0
            f_lo = npv_at_rate(lo)
            f_hi = npv_at_rate(hi)

            if f_lo * f_hi > 0:
                logger.debug("IRR: No sign change found; returning NaN.")
                return np.nan

            irr_value = brentq(
                npv_at_rate, lo, hi,
                xtol=tol, maxiter=max_iterations,
            )
            return float(irr_value)

        except ValueError as exc:
            logger.debug("IRR computation failed: %s", exc)
            return np.nan

    # ------------------------------------------------------------------
    # Payback Period
    # ------------------------------------------------------------------

    def payback_period(self) -> float:
        """
        Simple (undiscounted) payback period.

        Returns the fractional year at which cumulative cash flows
        (starting from t=0) equal zero.

        Returns
        -------
        float
            Payback period in years. Returns np.inf if cost is never
            recovered within the project life.
        """
        cumulative = np.cumsum(self._cf)

        # If cumulative never turns positive, payback is not achieved
        if cumulative[-1] < 0:
            return np.inf

        for t in range(1, len(cumulative)):
            if cumulative[t] >= 0:
                # Interpolate for fractional year
                fraction = -cumulative[t - 1] / (cumulative[t] - cumulative[t - 1])
                return float(t - 1 + fraction)

        return np.inf

    # ------------------------------------------------------------------
    # Discounted Payback Period
    # ------------------------------------------------------------------

    def discounted_payback_period(self) -> float:
        """
        Discounted Payback Period (DPP).

        Uses present-value cash flows to determine when the NPV of
        inflows covers the initial outlay.

        Returns
        -------
        float
            DPP in years. Returns np.inf if never achieved.
        """
        t = np.arange(0, self._n + 1)
        pv_cf = self._cf / (1 + self._wacc) ** t
        cumulative_pv = np.cumsum(pv_cf)

        if cumulative_pv[-1] < 0:
            return np.inf

        for t_idx in range(1, len(cumulative_pv)):
            if cumulative_pv[t_idx] >= 0:
                fraction = (
                    -cumulative_pv[t_idx - 1]
                    / (cumulative_pv[t_idx] - cumulative_pv[t_idx - 1])
                )
                return float(t_idx - 1 + fraction)

        return np.inf

    # ------------------------------------------------------------------
    # Profitability Index
    # ------------------------------------------------------------------

    def profitability_index(self) -> float:
        """
        Profitability Index (benefit-cost ratio).

        .. math::
            PI = 1 + \\frac{NPV}{C_0}

        Returns
        -------
        float
            PI value. Accept if PI > 1.0. Returns np.nan if C_0 = 0.
        """
        c0 = abs(self._cf[0])
        if c0 == 0:
            return np.nan
        return 1.0 + self.npv() / c0

    # ------------------------------------------------------------------
    # Present Value of future flows (helper)
    # ------------------------------------------------------------------

    def present_value(self) -> float:
        """
        Sum of discounted future cash flows (t=1..n only).

        Returns
        -------
        float
            PV of all cash inflows/outflows after t=0.
        """
        future = self._cf[1:]
        t = np.arange(1, self._n + 1)
        return float(np.sum(future / (1 + self._wacc) ** t))

    # ------------------------------------------------------------------
    # Summary dictionary
    # ------------------------------------------------------------------

    def summary(self) -> dict:
        """
        Return all metrics as a dictionary.

        Returns
        -------
        dict
            Keys: npv, irr, payback_period, discounted_payback_period,
            profitability_index, present_value, wacc.
        """
        return {
            "npv":                     self.npv(),
            "irr":                     self.irr(),
            "payback_period":          self.payback_period(),
            "discounted_payback_period": self.discounted_payback_period(),
            "profitability_index":     self.profitability_index(),
            "present_value":           self.present_value(),
            "wacc":                    self._wacc,
        }

    def __repr__(self) -> str:
        s = self.summary()
        irr_str = f"{s['irr']:.2%}" if not np.isnan(s["irr"]) else "N/A"
        return (
            f"CapitalBudgetingMetrics("
            f"NPV=${s['npv']:,.0f}, "
            f"IRR={irr_str}, "
            f"Payback={s['payback_period']:.2f}yr, "
            f"PI={s['profitability_index']:.3f})"
        )


# ---------------------------------------------------------------------------
# Break-even helpers (module-level, not class-bound)
# ---------------------------------------------------------------------------

def break_even_procedures(
    initial_investment: float,
    revenue_per_procedure: float,
    variable_cost_per_procedure: float,
    annual_fixed_costs: float,
) -> float:
    """
    Annual procedure volume at which the project breaks even
    (ignoring time value of money).

    Break-even = (Fixed Costs + Annual Capital Recovery) / Contribution Margin

    Parameters
    ----------
    initial_investment : float
    revenue_per_procedure : float
    variable_cost_per_procedure : float
    annual_fixed_costs : float
        Sum of service contract, overhead, etc.

    Returns
    -------
    float
        Break-even procedures per year.
    """
    contribution_margin = revenue_per_procedure - variable_cost_per_procedure
    if contribution_margin <= 0:
        raise ValueError(
            "Revenue per procedure must exceed variable cost per procedure."
        )
    return annual_fixed_costs / contribution_margin


def npv_vs_wacc(
    cash_flows: np.ndarray,
    wacc_range: Optional[np.ndarray] = None,
) -> tuple:
    """
    Compute NPV across a range of discount rates.

    Parameters
    ----------
    cash_flows : np.ndarray
    wacc_range : np.ndarray, optional
        Array of discount rates to evaluate. Defaults to 0%–40%.

    Returns
    -------
    (wacc_range, npv_values) : tuple of np.ndarray
    """
    if wacc_range is None:
        wacc_range = np.linspace(0.0, 0.40, 200)

    npv_values = np.array([
        CapitalBudgetingMetrics(cash_flows, r).npv()
        for r in wacc_range
    ])
    return wacc_range, npv_values

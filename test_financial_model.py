"""
test_financial_model.py
-----------------------
Unit tests for the da Vinci capital budgeting analysis framework.

Run with:
    pytest tests/ -v --tb=short

Coverage
--------
- DataLoader: CSV parsing, validation, error handling
- CapitalBudgetingMetrics: NPV, IRR, Payback, DPP, PI
- FinancialModel: Revenue, Costs, Cash flows, Scenarios
"""

import math
import os
import tempfile

import numpy as np
import pandas as pd
import pytest

from src.config import ModelParameters
from src.data_loader import DataLoader, DataValidationError
from src.financial_model import FinancialModel
from src.metrics import (
    CapitalBudgetingMetrics,
    break_even_procedures,
    npv_vs_wacc,
)


# ===========================================================================
# Fixtures
# ===========================================================================

@pytest.fixture
def default_params():
    """Standard model parameters for testing."""
    return ModelParameters(
        initial_investment=2_500_000,
        project_life=10,
        wacc=0.10,
        tax_rate=0.25,
        salvage_value=150_000,
        annual_service_contract=150_000,
        variable_cost_per_procedure=800,
        fixed_overhead=80_000,
        depreciation_years=7,
        marketing_cost_year1=50_000,
        marketing_growth=-0.10,
        staff_training_cost=30_000,
        annual_procedures_year1=250,
        procedure_volume_growth=0.08,
        revenue_per_procedure=5_500,
        revenue_growth_rate=0.03,
        simulation_iterations=500,   # Fewer for test speed
    )


@pytest.fixture
def simple_cash_flows():
    """Simple deterministic cash flows for metric validation."""
    # Year 0: -1,000,000 investment
    # Years 1-5: +300,000 per year
    return np.array([-1_000_000, 300_000, 300_000, 300_000, 300_000, 300_000])


@pytest.fixture
def known_npv_cash_flows():
    """
    Cash flows with known analytical NPV.
    CF = [-1000, 500, 500, 500] at r=10%
    NPV = -1000 + 500/1.1 + 500/1.21 + 500/1.331 = 243.43
    """
    return np.array([-1000.0, 500.0, 500.0, 500.0])


@pytest.fixture
def sample_csv(tmp_path):
    """Write a valid assumptions CSV to a temp file."""
    content = """parameter,value,unit,description
initial_investment,2500000,USD,Total cost
project_life,10,years,Project horizon
wacc,0.10,ratio,Hurdle rate
tax_rate,0.25,ratio,Tax rate
salvage_value,150000,USD,Residual value
annual_service_contract,150000,USD,Service contract
annual_procedures_year1,250,count,Year 1 procedures
procedure_volume_growth,0.08,ratio,Volume growth
revenue_per_procedure,5500,USD,Revenue per procedure
revenue_growth_rate,0.03,ratio,Revenue growth
variable_cost_per_procedure,800,USD,Variable cost
fixed_overhead,80000,USD,Fixed overhead
depreciation_years,7,years,Depreciation
marketing_cost_year1,50000,USD,Marketing
marketing_growth,-0.10,ratio,Marketing growth
staff_training_cost,30000,USD,Training
simulation_iterations,500,count,MC iterations
mc_procedure_volume_std,0.15,ratio,Vol std
mc_revenue_per_procedure_std,0.10,ratio,Rev std
mc_variable_cost_std,0.12,ratio,Cost std
mc_wacc_std,0.02,ratio,WACC std
scenario_best_volume_mult,1.30,ratio,Best vol
scenario_worst_volume_mult,0.70,ratio,Worst vol
scenario_best_revenue_mult,1.15,ratio,Best rev
scenario_worst_revenue_mult,0.85,ratio,Worst rev
scenario_best_cost_mult,0.90,ratio,Best cost
scenario_worst_cost_mult,1.20,ratio,Worst cost
"""
    csv_file = tmp_path / "assumptions.csv"
    csv_file.write_text(content)
    return str(csv_file)


# ===========================================================================
# Test: DataLoader
# ===========================================================================

class TestDataLoader:

    def test_load_valid_csv(self, sample_csv):
        loader = DataLoader(sample_csv)
        params = loader.load()
        assert isinstance(params, ModelParameters)
        assert params.initial_investment == 2_500_000
        assert params.wacc == pytest.approx(0.10)
        assert params.project_life == 10

    def test_file_not_found_raises(self):
        loader = DataLoader("nonexistent_file.csv")
        with pytest.raises(FileNotFoundError):
            loader.load()

    def test_missing_required_column_raises(self, tmp_path):
        # CSV without 'value' column
        bad_csv = tmp_path / "bad.csv"
        bad_csv.write_text("parameter,description\nwacc,Hurdle rate\n")
        loader = DataLoader(str(bad_csv))
        with pytest.raises(DataValidationError):
            loader.load()

    def test_raw_dataframe_available_after_load(self, sample_csv):
        loader = DataLoader(sample_csv)
        loader.load()
        assert loader.raw_dataframe is not None
        assert "parameter" in loader.raw_dataframe.columns

    def test_default_values_applied_for_missing_params(self, tmp_path):
        """CSV with only required params should fill defaults for the rest."""
        minimal_csv = tmp_path / "minimal.csv"
        minimal_csv.write_text(
            "parameter,value\ninitial_investment,1000000\nproject_life,5\n"
        )
        loader = DataLoader(str(minimal_csv))
        params = loader.load()
        # Defaults should be in place
        assert params.wacc == ModelParameters().wacc
        assert params.tax_rate == ModelParameters().tax_rate


# ===========================================================================
# Test: CapitalBudgetingMetrics — NPV
# ===========================================================================

class TestNPV:

    def test_known_npv_value(self, known_npv_cash_flows):
        """NPV of [-1000, 500, 500, 500] at 10% ≈ 243.43"""
        m = CapitalBudgetingMetrics(known_npv_cash_flows, 0.10)
        expected = -1000 + 500 / 1.1 + 500 / 1.21 + 500 / 1.331
        assert m.npv() == pytest.approx(expected, rel=1e-6)

    def test_npv_zero_at_irr(self, simple_cash_flows):
        """NPV should be (approximately) zero when discounted at IRR."""
        m = CapitalBudgetingMetrics(simple_cash_flows, 0.10)
        irr = m.irr()
        assert not np.isnan(irr)
        m_at_irr = CapitalBudgetingMetrics(simple_cash_flows, irr)
        assert abs(m_at_irr.npv()) < 1e-4   # Essentially zero

    def test_npv_negative_at_very_high_wacc(self, simple_cash_flows):
        """At WACC=90%, NPV should be deeply negative."""
        m = CapitalBudgetingMetrics(simple_cash_flows, 0.90)
        assert m.npv() < 0

    def test_npv_positive_at_zero_wacc(self, simple_cash_flows):
        """At WACC=0%, NPV = sum of all cash flows."""
        m = CapitalBudgetingMetrics(simple_cash_flows, 0.0)
        expected = np.sum(simple_cash_flows)
        assert m.npv() == pytest.approx(expected, rel=1e-9)

    def test_npv_array_input_types(self):
        """NPV should accept lists, tuples, and numpy arrays."""
        cfs = [-100, 60, 60]
        for cf_type in [cfs, tuple(cfs), np.array(cfs)]:
            m = CapitalBudgetingMetrics(cf_type, 0.10)
            assert isinstance(m.npv(), float)

    def test_npv_single_period(self):
        """Single future period: NPV = -C0 + CF1/(1+r)"""
        m = CapitalBudgetingMetrics([-100, 120], 0.10)
        expected = -100 + 120 / 1.10
        assert m.npv() == pytest.approx(expected)

    def test_npv_validates_1d_input(self):
        with pytest.raises(ValueError):
            CapitalBudgetingMetrics(np.array([[-100, 50], [60, 70]]), 0.10)

    def test_npv_requires_at_least_2_periods(self):
        with pytest.raises(ValueError):
            CapitalBudgetingMetrics(np.array([-100.0]), 0.10)


# ===========================================================================
# Test: CapitalBudgetingMetrics — IRR
# ===========================================================================

class TestIRR:

    def test_irr_simple_case(self, simple_cash_flows):
        """IRR should be positive for a profitable investment."""
        m = CapitalBudgetingMetrics(simple_cash_flows, 0.10)
        irr = m.irr()
        assert not np.isnan(irr)
        assert 0.15 < irr < 0.20   # Reasonable range for these cash flows

    def test_irr_negative_npv_investment(self):
        """Investment that loses money should have IRR < WACC."""
        # Revenue barely covers costs
        cfs = np.array([-1_000_000] + [80_000] * 10)
        m = CapitalBudgetingMetrics(cfs, 0.10)
        irr = m.irr()
        # IRR will be negative or very low
        assert np.isnan(irr) or irr < 0.10

    def test_irr_nan_for_all_negative_flows(self):
        """If future flows are all negative, IRR should return NaN."""
        cfs = np.array([-100.0, -50.0, -30.0])
        m = CapitalBudgetingMetrics(cfs, 0.10)
        irr = m.irr()
        assert np.isnan(irr)

    def test_irr_accept_reject_logic(self, simple_cash_flows):
        """IRR > WACC → accept; IRR < WACC → reject."""
        m = CapitalBudgetingMetrics(simple_cash_flows, 0.10)
        irr = m.irr()
        assert irr > 0.10   # Should accept at 10% hurdle


# ===========================================================================
# Test: CapitalBudgetingMetrics — Payback & DPP
# ===========================================================================

class TestPaybackPeriod:

    def test_payback_period_exact(self):
        """Payback at exactly year 3 when CF=333,333 × 3 = 1,000,000."""
        cfs = np.array([-1_000_000, 333_333, 333_333, 333_334])
        m = CapitalBudgetingMetrics(cfs, 0.10)
        pp = m.payback_period()
        assert pp == pytest.approx(3.0, abs=0.1)

    def test_payback_period_interpolated(self):
        """Test fractional-year payback interpolation."""
        cfs = np.array([-1_000, 600, 600])
        m = CapitalBudgetingMetrics(cfs, 0.10)
        pp = m.payback_period()
        assert 1.0 < pp < 2.0

    def test_payback_never_recovered(self):
        """Return inf when investment is never recovered."""
        cfs = np.array([-1_000_000, 50_000, 50_000, 50_000])
        m = CapitalBudgetingMetrics(cfs, 0.10)
        assert m.payback_period() == np.inf

    def test_discounted_payback_gt_simple_payback(self, simple_cash_flows):
        """DPP should always be >= simple payback period."""
        m = CapitalBudgetingMetrics(simple_cash_flows, 0.10)
        pp = m.payback_period()
        dpp = m.discounted_payback_period()
        assert dpp >= pp

    def test_discounted_payback_finite_for_profitable_project(self, default_params):
        """DPP should be finite for a positive-NPV project."""
        model = FinancialModel(default_params)
        cf_df = model.generate_cash_flows()
        cfs = np.concatenate([[-default_params.initial_investment], cf_df["free_cash_flow"].values])
        m = CapitalBudgetingMetrics(cfs, default_params.wacc)
        assert np.isfinite(m.discounted_payback_period())


# ===========================================================================
# Test: CapitalBudgetingMetrics — Profitability Index
# ===========================================================================

class TestProfitabilityIndex:

    def test_pi_positive_npv(self, known_npv_cash_flows):
        """PI > 1 for positive NPV investment."""
        m = CapitalBudgetingMetrics(known_npv_cash_flows, 0.10)
        assert m.profitability_index() > 1.0

    def test_pi_negative_npv(self):
        """PI < 1 for negative NPV investment."""
        cfs = np.array([-1_000_000, 50_000] * 5).reshape(-1)
        cfs[0] = -1_000_000
        m = CapitalBudgetingMetrics(np.array([-1_000_000, 50_000, 50_000, 50_000]), 0.10)
        assert m.profitability_index() < 1.0

    def test_pi_formula_consistency(self, known_npv_cash_flows):
        """PI should satisfy: PI = 1 + NPV / |C0|"""
        m = CapitalBudgetingMetrics(known_npv_cash_flows, 0.10)
        c0 = abs(known_npv_cash_flows[0])
        expected = 1.0 + m.npv() / c0
        assert m.profitability_index() == pytest.approx(expected, rel=1e-9)

    def test_pi_nan_for_zero_investment(self):
        """PI should return NaN when C0 = 0."""
        m = CapitalBudgetingMetrics(np.array([0.0, 100.0, 200.0]), 0.10)
        assert np.isnan(m.profitability_index())


# ===========================================================================
# Test: FinancialModel — Revenue & Cost Schedules
# ===========================================================================

class TestFinancialModel:

    def test_revenue_schedule_shape(self, default_params):
        model = FinancialModel(default_params)
        rev = model.revenue_schedule()
        assert len(rev) == default_params.project_life
        assert set(rev.columns) >= {"year", "procedures", "revenue_per_procedure", "gross_revenue"}

    def test_revenue_grows_over_time(self, default_params):
        model = FinancialModel(default_params)
        rev = model.revenue_schedule()
        assert rev["gross_revenue"].iloc[-1] > rev["gross_revenue"].iloc[0]

    def test_procedure_volume_grows(self, default_params):
        model = FinancialModel(default_params)
        rev = model.revenue_schedule()
        expected_y2 = default_params.annual_procedures_year1 * (1 + default_params.procedure_volume_growth)
        assert rev["procedures"].iloc[1] == pytest.approx(expected_y2, rel=1e-6)

    def test_cost_schedule_shape(self, default_params):
        model = FinancialModel(default_params)
        costs = model.cost_schedule()
        assert len(costs) == default_params.project_life
        assert "total_opex" in costs.columns

    def test_training_cost_only_year1(self, default_params):
        model = FinancialModel(default_params)
        costs = model.cost_schedule()
        assert costs["staff_training"].iloc[0] == default_params.staff_training_cost
        assert costs["staff_training"].iloc[1:].sum() == 0.0

    def test_cash_flow_shape(self, default_params):
        model = FinancialModel(default_params)
        cf = model.generate_cash_flows()
        assert len(cf) == default_params.project_life
        assert "free_cash_flow" in cf.columns
        assert "discounted_cf" in cf.columns
        assert "cumulative_dcf" in cf.columns

    def test_cash_flows_are_finite(self, default_params):
        model = FinancialModel(default_params)
        cf = model.generate_cash_flows()
        assert np.all(np.isfinite(cf["free_cash_flow"].values))

    def test_volume_multiplier_scales_revenue(self, default_params):
        model = FinancialModel(default_params)
        cf_base = model.generate_cash_flows(volume_mult=1.0)
        cf_high = model.generate_cash_flows(volume_mult=2.0)
        # Higher volume → higher revenue
        assert cf_high["gross_revenue"].sum() > cf_base["gross_revenue"].sum()

    def test_depreciation_schedule_zero_after_life(self, default_params):
        model = FinancialModel(default_params)
        dep = model.depreciation_schedule()
        # After depreciation_years, depreciation should be 0
        after = dep[dep["year"] > default_params.depreciation_years]
        if len(after) > 0:
            assert (after["depreciation"] == 0).all()

    def test_scenario_analysis_returns_three_scenarios(self, default_params):
        model = FinancialModel(default_params)
        scenarios = model.scenario_cash_flows()
        assert set(scenarios.keys()) == {"Best Case", "Base Case", "Worst Case"}

    def test_best_case_npv_gt_worst_case(self, default_params):
        from src.metrics import CapitalBudgetingMetrics
        model = FinancialModel(default_params)
        scenarios = model.scenario_cash_flows()
        results = {}
        for name, df in scenarios.items():
            cfs = np.concatenate([[-default_params.initial_investment], df["free_cash_flow"].values])
            results[name] = CapitalBudgetingMetrics(cfs, default_params.wacc).npv()
        assert results["Best Case"] > results["Base Case"] > results["Worst Case"]

    def test_monte_carlo_output_shape(self, default_params):
        model = FinancialModel(default_params)
        npv_dist, irr_dist = model.monte_carlo(verbose=False)
        assert len(npv_dist) == default_params.simulation_iterations
        assert len(irr_dist) == default_params.simulation_iterations

    def test_monte_carlo_mean_close_to_base_npv(self, default_params):
        """Monte Carlo mean NPV should be reasonably close to base NPV."""
        from src.metrics import CapitalBudgetingMetrics
        model = FinancialModel(default_params)
        cf_df = model.generate_cash_flows()
        base_cfs = np.concatenate([[-default_params.initial_investment], cf_df["free_cash_flow"].values])
        base_npv = CapitalBudgetingMetrics(base_cfs, default_params.wacc).npv()

        npv_dist, _ = model.monte_carlo(verbose=False, seed=42)
        mc_mean = np.mean(npv_dist)
        # Mean should be within 50% of base NPV (wide tolerance for stochastic)
        assert abs(mc_mean - base_npv) / abs(base_npv) < 0.50

    def test_sensitivity_analysis_returns_dataframe(self, default_params):
        model = FinancialModel(default_params)
        df = model.sensitivity_analysis(delta=0.10)
        assert isinstance(df, pd.DataFrame)
        assert "parameter" in df.columns
        assert "npv_range" in df.columns
        # Sorted descending by range
        assert df["npv_range"].is_monotonic_decreasing


# ===========================================================================
# Test: Break-Even Analysis
# ===========================================================================

class TestBreakEven:

    def test_break_even_positive(self):
        be = break_even_procedures(
            initial_investment=2_500_000,
            revenue_per_procedure=5_500,
            variable_cost_per_procedure=800,
            annual_fixed_costs=280_000,
        )
        assert be > 0
        assert be < 1000   # Reasonable range

    def test_break_even_zero_when_no_fixed_costs(self):
        be = break_even_procedures(
            initial_investment=1_000_000,
            revenue_per_procedure=5_000,
            variable_cost_per_procedure=3_000,
            annual_fixed_costs=0,
        )
        assert be == pytest.approx(0.0)

    def test_break_even_raises_on_zero_margin(self):
        with pytest.raises(ValueError):
            break_even_procedures(
                initial_investment=1_000_000,
                revenue_per_procedure=800,
                variable_cost_per_procedure=800,
                annual_fixed_costs=100_000,
            )

    def test_break_even_raises_on_negative_margin(self):
        with pytest.raises(ValueError):
            break_even_procedures(
                initial_investment=1_000_000,
                revenue_per_procedure=500,
                variable_cost_per_procedure=800,
                annual_fixed_costs=100_000,
            )


# ===========================================================================
# Test: NPV vs WACC curve
# ===========================================================================

class TestNPVvsWACC:

    def test_npv_vs_wacc_monotonically_decreasing(self, simple_cash_flows):
        """NPV should decrease as discount rate increases."""
        rates, npvs = npv_vs_wacc(simple_cash_flows)
        diffs = np.diff(npvs)
        assert np.all(diffs <= 0), "NPV should decrease as WACC increases"

    def test_npv_vs_wacc_default_range(self, simple_cash_flows):
        rates, npvs = npv_vs_wacc(simple_cash_flows)
        assert rates[0] == pytest.approx(0.0)
        assert rates[-1] == pytest.approx(0.40)

    def test_npv_vs_wacc_custom_range(self, simple_cash_flows):
        custom_rates = np.array([0.05, 0.10, 0.15])
        rates, npvs = npv_vs_wacc(simple_cash_flows, wacc_range=custom_rates)
        assert len(npvs) == 3


# ===========================================================================
# Test: Metrics Summary
# ===========================================================================

class TestMetricsSummary:

    def test_summary_contains_all_keys(self, simple_cash_flows):
        m = CapitalBudgetingMetrics(simple_cash_flows, 0.10)
        s = m.summary()
        expected_keys = {
            "npv", "irr", "payback_period", "discounted_payback_period",
            "profitability_index", "present_value", "wacc",
        }
        assert expected_keys == set(s.keys())

    def test_repr_string(self, simple_cash_flows):
        m = CapitalBudgetingMetrics(simple_cash_flows, 0.10)
        r = repr(m)
        assert "NPV=" in r
        assert "IRR=" in r
        assert "PI=" in r

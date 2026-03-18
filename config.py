"""
config.py
---------
Global configuration, constants, and default parameters for the
da Vinci capital budgeting analysis framework.
"""

from dataclasses import dataclass, field
from typing import Dict, List


# ---------------------------------------------------------------------------
# Plot styling
# ---------------------------------------------------------------------------
PLOT_STYLE = "seaborn-v0_8-whitegrid"
FIGURE_DPI = 150
COLOR_PALETTE = {
    "primary":   "#1f4e79",   # deep navy
    "secondary": "#2e86c1",   # medium blue
    "accent":    "#e74c3c",   # red (negative / warning)
    "positive":  "#27ae60",   # green (positive NPV)
    "neutral":   "#f39c12",   # amber (neutral / warning)
    "light":     "#d6eaf8",   # pale blue fill
    "dark":      "#1a252f",   # near-black
    "best":      "#1abc9c",   # teal
    "worst":     "#c0392b",   # dark red
    "base":      "#2980b9",   # base blue
}

SCENARIO_COLORS = {
    "Best Case":  COLOR_PALETTE["best"],
    "Base Case":  COLOR_PALETTE["base"],
    "Worst Case": COLOR_PALETTE["worst"],
}


# ---------------------------------------------------------------------------
# Validation bounds — any loaded parameter outside these is flagged
# ---------------------------------------------------------------------------
PARAMETER_BOUNDS: Dict[str, tuple] = {
    "initial_investment":          (100_000,   20_000_000),
    "project_life":                (1,          30),
    "wacc":                        (0.01,       0.50),
    "tax_rate":                    (0.0,        0.60),
    "salvage_value":               (0,          5_000_000),
    "annual_service_contract":     (0,          1_000_000),
    "annual_procedures_year1":     (1,          5_000),
    "procedure_volume_growth":     (-0.50,      1.00),
    "revenue_per_procedure":       (100,        50_000),
    "revenue_growth_rate":         (-0.20,      0.50),
    "variable_cost_per_procedure": (0,          20_000),
    "fixed_overhead":              (0,          2_000_000),
    "depreciation_years":          (1,          20),
    "simulation_iterations":       (100,        100_000),
}


# ---------------------------------------------------------------------------
# Sensitivity analysis — parameters to vary ± these fractions
# ---------------------------------------------------------------------------
SENSITIVITY_PARAMS: List[str] = [
    "initial_investment",
    "revenue_per_procedure",
    "annual_procedures_year1",
    "wacc",
    "variable_cost_per_procedure",
    "procedure_volume_growth",
    "annual_service_contract",
    "revenue_growth_rate",
]
SENSITIVITY_DELTA = 0.10   # ±10 % change for tornado chart


# ---------------------------------------------------------------------------
# Output defaults
# ---------------------------------------------------------------------------
DEFAULT_OUTPUT_DIR = "results"
DEFAULT_CHART_FORMAT = "png"

# Report section separator
SECTION_LINE = "=" * 70
SUBSECTION_LINE = "-" * 70


# ---------------------------------------------------------------------------
# Dataclass: ModelParameters
# ---------------------------------------------------------------------------
@dataclass
class ModelParameters:
    """
    Typed container for all model inputs.
    Populated by DataLoader and consumed by FinancialModel.
    """
    # Core investment
    initial_investment: float = 2_500_000.0
    project_life: int = 10
    wacc: float = 0.10
    tax_rate: float = 0.25
    salvage_value: float = 150_000.0

    # Operating costs
    annual_service_contract: float = 150_000.0
    variable_cost_per_procedure: float = 800.0
    fixed_overhead: float = 80_000.0
    depreciation_years: int = 7
    marketing_cost_year1: float = 50_000.0
    marketing_growth: float = -0.10
    staff_training_cost: float = 30_000.0

    # Revenue drivers
    annual_procedures_year1: float = 250.0
    procedure_volume_growth: float = 0.08
    revenue_per_procedure: float = 5_500.0
    revenue_growth_rate: float = 0.03

    # Monte Carlo
    simulation_iterations: int = 10_000
    mc_procedure_volume_std: float = 0.15
    mc_revenue_per_procedure_std: float = 0.10
    mc_variable_cost_std: float = 0.12
    mc_wacc_std: float = 0.02

    # Scenario multipliers
    scenario_best_volume_mult: float = 1.30
    scenario_worst_volume_mult: float = 0.70
    scenario_best_revenue_mult: float = 1.15
    scenario_worst_revenue_mult: float = 0.85
    scenario_best_cost_mult: float = 0.90
    scenario_worst_cost_mult: float = 1.20

    def to_dict(self) -> dict:
        """Return parameters as plain dictionary."""
        import dataclasses
        return dataclasses.asdict(self)

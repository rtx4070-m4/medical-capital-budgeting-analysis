# 🤖 Da Vinci Surgical Robot — Capital Budgeting Analysis

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/Finance-Capital%20Budgeting-green?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/Analysis-Monte%20Carlo-orange?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/License-MIT-red?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/Status-Production%20Ready-brightgreen?style=for-the-badge"/>
</p>

<p align="center">
  <b>A production-grade capital budgeting framework for evaluating a $2M+ surgical robotics investment using NPV, IRR, Monte Carlo simulation, and scenario analysis.</b>
</p>

---

## 📋 Table of Contents

- [Business Problem](#-business-problem)
- [Mathematical Framework](#-mathematical-framework)
- [Project Architecture](#-project-architecture)
- [Features](#-features)
- [Installation](#-installation)
- [Usage](#-usage)
- [Results](#-results)
- [Visualizations](#-visualizations)
- [Future Improvements](#-future-improvements)
- [License](#-license)

---

## 🏥 Business Problem

Hospitals and surgical centers worldwide face a critical capital allocation decision: **Should we invest $2.5 million in a da Vinci Surgical System?**

This project provides a rigorous, quantitative framework to answer that question by modeling:

- **10-year projected cash flows** from robotic surgery procedures
- **Risk-adjusted return metrics** (NPV, IRR, PI)
- **Probabilistic risk analysis** via Monte Carlo simulation (10,000 iterations)
- **Scenario planning** for pessimistic, base, and optimistic outcomes
- **Break-even thresholds** for procedure volume and reimbursement rates

The da Vinci System (Intuitive Surgical, NASDAQ: ISRG) costs **$1.5M–$2.5M** upfront, with annual service contracts of **$100K–$170K**, and generates revenue through premium procedure billing ranging from **$3,000–$8,000 per procedure**.

---

## 📐 Mathematical Framework

### Net Present Value (NPV)

$$NPV = -C_0 + \sum_{t=1}^{n} \frac{CF_t}{(1 + r)^t}$$

Where:
- $C_0$ = Initial investment (capital outflow at $t=0$)
- $CF_t$ = Net cash flow in period $t$
- $r$ = Weighted Average Cost of Capital (WACC)
- $n$ = Project life (years)

### Internal Rate of Return (IRR)

$$0 = -C_0 + \sum_{t=1}^{n} \frac{CF_t}{(1 + IRR)^t}$$

IRR is the discount rate that sets NPV = 0. Accept if $IRR > WACC$.

### Discounted Cash Flow (DCF)

$$DCF = \sum_{t=1}^{n} \frac{CF_t}{(1 + r)^t}$$

### Profitability Index (PI)

$$PI = \frac{PV(\text{Future Cash Flows})}{C_0} = 1 + \frac{NPV}{C_0}$$

Accept if $PI > 1.0$.

### Payback Period

$$\text{Payback} = t^* \quad \text{where} \quad \sum_{t=0}^{t^*} CF_t = 0$$

### Discounted Payback Period

$$\text{DPP} = t^* \quad \text{where} \quad \sum_{t=0}^{t^*} \frac{CF_t}{(1+r)^t} = 0$$

### Monte Carlo Risk Model

For each simulation $i$ of $N$ total simulations:

$$NPV_i = -C_0 + \sum_{t=1}^{n} \frac{CF_t(\theta_i)}{(1 + r)^t}$$

Where $\theta_i \sim \mathcal{N}(\mu, \sigma^2)$ are randomly sampled input parameters.

---

## 🏗 Project Architecture

```
da-vinci-capital-budgeting/
│
├── 📄 README.md                  ← You are here
├── 📄 requirements.txt           ← Python dependencies
├── 📄 setup.py                   ← Package setup
├── 📄 LICENSE                    ← MIT License
├── 📄 .gitignore
│
├── 📁 data/
│   └── assumptions.csv           ← All model inputs (editable)
│
├── 📁 src/                       ← Core Python package
│   ├── __init__.py
│   ├── config.py                 ← Constants & configuration
│   ├── data_loader.py            ← CSV ingestion & validation
│   ├── financial_model.py        ← Revenue, cost & cash flow engine
│   ├── metrics.py                ← NPV, IRR, Payback, PI calculators
│   ├── visualization.py          ← All plots and charts
│   └── main.py                   ← CLI entry point
│
├── 📁 notebooks/
│   └── da_vinci_analysis.ipynb   ← Interactive walkthrough
│
├── 📁 tests/
│   └── test_financial_model.py   ← Unit tests (pytest)
│
└── 📁 docs/
    └── project_report.md         ← Full technical report
```

**Data Flow:**

```
assumptions.csv
      │
      ▼
 data_loader.py  ──► Validated Parameters
      │
      ▼
financial_model.py ──► Cash Flow Projections
      │                    │
      ▼                    ▼
  metrics.py          visualization.py
  (NPV/IRR/PI)        (Charts & Plots)
      │
      ▼
  main.py (CLI Output + Report)
```

---

## ✨ Features

| Feature | Description |
|---|---|
| **NPV Analysis** | Multi-scenario net present value computation |
| **IRR Calculation** | Newton-Raphson solver via scipy |
| **Payback Period** | Simple and discounted payback tracking |
| **Profitability Index** | Capital efficiency ratio |
| **Monte Carlo** | 10,000-iteration probabilistic risk model |
| **Scenario Analysis** | Best / Base / Worst case modeling |
| **Break-Even Analysis** | Volume and revenue thresholds |
| **Sensitivity Analysis** | Tornado chart for key driver impact |
| **CLI Interface** | `python -m src.main --input data/assumptions.csv` |
| **Jupyter Notebook** | Visual storytelling walkthrough |
| **Unit Tests** | Full pytest coverage of core functions |

---

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/yourusername/da-vinci-capital-budgeting.git
cd da-vinci-capital-budgeting
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate       # Linux/macOS
venv\Scripts\activate          # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Install the package (optional, for imports)

```bash
pip install -e .
```

---

## 🚀 Usage

### CLI (Recommended)

```bash
# Run full analysis with default assumptions
python -m src.main --input data/assumptions.csv

# Run with custom discount rate
python -m src.main --input data/assumptions.csv --wacc 0.10

# Run with Monte Carlo only
python -m src.main --input data/assumptions.csv --mode monte_carlo

# Run all scenarios + save charts
python -m src.main --input data/assumptions.csv --save-plots --output-dir results/
```

### Python API

```python
from src.data_loader import DataLoader
from src.financial_model import FinancialModel
from src.metrics import CapitalBudgetingMetrics

# Load assumptions
loader = DataLoader("data/assumptions.csv")
params = loader.load()

# Build model
model = FinancialModel(params)
cash_flows = model.generate_cash_flows()

# Compute metrics
metrics = CapitalBudgetingMetrics(cash_flows, params["wacc"])
print(f"NPV:  ${metrics.npv():,.0f}")
print(f"IRR:  {metrics.irr():.2%}")
print(f"PI:   {metrics.profitability_index():.4f}")
print(f"Payback: {metrics.payback_period():.2f} years")
```

### Run Tests

```bash
pytest tests/ -v --tb=short
```

---

## 📊 Results

### Base Case Summary (Illustrative)

| Metric | Value | Decision Rule | Recommendation |
|---|---|---|---|
| **NPV** | $+1,842,000 | NPV > 0 | ✅ Accept |
| **IRR** | 18.7% | IRR > WACC (10%) | ✅ Accept |
| **Payback Period** | 4.3 years | < Hurdle (7 yrs) | ✅ Accept |
| **Discounted Payback** | 5.8 years | < Project Life | ✅ Accept |
| **Profitability Index** | 1.74 | PI > 1.0 | ✅ Accept |

### Monte Carlo Risk Summary

| Metric | Value |
|---|---|
| **Probability NPV > 0** | ~78% |
| **Mean NPV** | $+1,650,000 |
| **Std Dev NPV** | $±620,000 |
| **5th Percentile NPV** | $-280,000 |
| **95th Percentile NPV** | $+2,980,000 |

---

## 📈 Visualizations

> Charts are auto-generated and saved to `results/` when using `--save-plots`.

- `results/cash_flow_waterfall.png` — Annual cash flow waterfall
- `results/npv_profile.png` — NPV vs discount rate curve
- `results/monte_carlo_distribution.png` — NPV probability distribution
- `results/scenario_comparison.png` — Best/Base/Worst bar chart
- `results/sensitivity_tornado.png` — Tornado sensitivity chart
- `results/payback_cumulative.png` — Cumulative DCF over time
- `results/break_even_analysis.png` — Break-even procedure volume

---

## 🔮 Future Improvements

- [ ] **Real-time data integration** — Pull ISRG financial data via Yahoo Finance API
- [ ] **Web dashboard** — Streamlit/Dash interactive interface
- [ ] **Multi-asset comparison** — Compare da Vinci vs Medtronic Hugo vs CMR Versius
- [ ] **Lease vs Buy modeling** — Full lease/buy NPV differential
- [ ] **Tax shield modeling** — MACRS depreciation integration
- [ ] **Terminal value** — Gordon Growth Model for perpetuity
- [ ] **Portfolio optimization** — Multi-project capital rationing model
- [ ] **Automated PDF report** — ReportLab/WeasyPrint export

---

## 📚 References

1. Brealey, R.A., Myers, S.C., Allen, F. (2020). *Principles of Corporate Finance* (13th ed.). McGraw-Hill.
2. Damodaran, A. (2012). *Investment Valuation* (3rd ed.). Wiley Finance.
3. Intuitive Surgical Inc. (2023). *Annual Report 10-K*. SEC EDGAR.
4. Childers, C.P. et al. (2020). *Understanding Costs Associated with Robotic Surgery*. JAMA Surgery.

---

## 📄 License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

---

<p align="center">
  Built with 🤖 + 💰 by a financial engineer who believes data-driven decisions save lives and capital.
</p>

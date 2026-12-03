

# Decision Optimization Platform

A Python-based decision optimization platform for marketing budget allocation. The platform uses mathematical optimization, statistical analysis and simulation to identify budget allocations that maximize expected revenue while accounting for uncertainty and downside risk.

## Project Overview

Marketing budgets are often distributed across multiple channels using historical performance, intuition or fixed allocation rules.

This project explores how mathematical optimization and predictive modelling can improve that process.

The platform estimates channel-specific revenue response curves, optimizes budget allocation under constraints, evaluates alternative scenarios and quantifies uncertainty through Monte Carlo simulation.

It also includes a KPI forecasting module and an interactive Streamlit dashboard.

## Features

### 1. Budget Optimization
- Estimate diminishing-returns revenue response curves.
- Optimize budget allocation across marketing channels.
- Enforce total budget and maximum channel allocation constraints.
- Compare optimized allocation against equal and historical allocation strategies.

### 2. Scenario Analysis
- Evaluate optimistic, base and pessimistic scenarios.
- Apply channel-specific performance adjustments.
- Compare how changing assumptions affects optimal allocation and expected revenue.

### 3. Sensitivity Analysis
- Evaluate the impact of changes in response curve parameters.
- Identify which marketing channels and assumptions have the greatest influence on predicted revenue.
- Measure changes in optimal budget allocation.

### 4. Monte Carlo Simulation
- Simulate uncertainty in channel performance.
- Model correlations between marketing channels.
- Generate distributions of possible revenue outcomes.
- Calculate Value at Risk (VaR) and Conditional Value at Risk (CVaR).

### 5. Risk-Adjusted Optimization
- Optimize budget allocation using both expected revenue and downside performance.
- Allow users to control risk aversion.
- Compare standard and risk-adjusted allocations.

### 6. KPI Forecasting
- Forecast impressions, clicks, conversions and revenue.
- Use a funnel-based forecasting approach.
- Calculate CTR, conversion rate, CPC, CPA and ROAS.

### 7. Interactive Dashboard
- Explore budget allocation strategies.
- Adjust budget and risk-aversion parameters.
- Visualize predicted performance.
- Examine revenue uncertainty and downside risk.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core implementation |
| NumPy | Numerical calculations and simulation |
| Pandas | Data manipulation |
| SciPy | Constrained numerical optimization |
| Plotly | Interactive visualizations |
| Streamlit | Dashboard |
| Pytest | Automated testing |

## Project Structure

```text
decision-optimization-platform/
│
├── app.py
├── requirements.txt
├── README.md
│
├── data/
│   └── historical_campaigns.csv
│
├── src/
│   ├── data/
│   │   └── generate_data.py
│   │
│   ├── optimization/
│   │   ├── budget_optimizer.py
│   │   └── risk_optimizer.py
│   │
│   ├── analytics/
│   │   ├── scenario_analysis.py
│   │   └── sensitivity_analysis.py
│   │
│   ├── simulation/
│   │   └── monte_carlo.py
│   │
│   └── forecasting/
│       └── kpi_forecaster.py
│
└── tests/
    ├── conftest.py
    ├── test_monte_carlo.py
    ├── test_risk_optimizer.py
    └── test_kpi_forecaster.py
```

## Installation

### 1. Clone the repository

```bash
git clone YOUR_REPOSITORY_URL
cd decision-optimization-platform
```

### 2. Create a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Running the Dashboard

From the project root:

```bash
python -m streamlit run app.py
```

The dashboard will open in your browser.

## Running Tests

Run the complete test suite:

```bash
python -m pytest -v
```

Run tests for an individual module:

```bash
python -m pytest tests/test_monte_carlo.py -v
```

## Methodology

### Revenue Response Curves

Marketing channels exhibit diminishing returns as additional budget is allocated.

The platform models this relationship using an exponential saturation function:

\[
R_i(x_i) = a_i(1-e^{-b_i x_i})
\]

Where:

- \(x_i\) is the budget allocated to channel \(i\).
- \(a_i\) represents the estimated revenue saturation ceiling.
- \(b_i\) controls the rate of diminishing returns.

### Budget Optimization

The standard optimizer maximizes total predicted revenue:

\[
\max_{x_1,\ldots,x_n}
\sum_{i=1}^{n} R_i(x_i)
\]

Subject to:

\[
\sum_{i=1}^{n}x_i = B
\]

\[
0 \leq x_i \leq \alpha B
\]

Where:

- \(B\) is the total available budget.
- \(\alpha\) is the maximum permitted channel budget share.

### Risk-Adjusted Optimization

The risk-adjusted optimizer balances expected revenue against downside performance:

\[
\max_x
(1-\lambda)E[R(x)]
+
\lambda CVaR_{5\%}(R(x))
\]

Where:

- \(E[R(x)]\) is expected simulated revenue.
- \(CVaR_{5\%}\) is average revenue in the worst 5% of simulations.
- \(\lambda\) controls risk aversion.

### Monte Carlo Simulation

Correlated random variables are used to simulate uncertainty in channel performance.

The resulting revenue distribution provides estimates of:

- Expected revenue.
- Revenue volatility.
- Value at Risk (VaR).
- Conditional Value at Risk (CVaR).
- Probability of falling below a specified ROAS threshold.

### KPI Forecasting

The forecasting module uses a marketing funnel:

```text
Impressions
    |
    v
Clicks
    |
    v
Conversions
    |
    v
Revenue
```

Each stage is calculated using channel-specific performance rates estimated from historical data.

## Data and Assumptions

The current dataset is synthetically generated and represents monthly campaign performance across five marketing channels:

- Google Ads
- Facebook
- LinkedIn
- Email
- Referral

The dataset is used to demonstrate the platform's modelling and optimization capabilities.

Important limitations:

- Synthetic data does not represent verified real-world marketing performance.
- Response curves are estimated from historical averages.
- Scenario adjustments and uncertainty parameters are illustrative assumptions.
- Correlations between channels are assumed rather than empirically established.
- The optimization results should not be interpreted as evidence of actual causal revenue improvements.

The platform is intended as a demonstration of decision optimization methodology rather than a production-ready marketing attribution system.

## Future Improvements

- Incorporate real marketing campaign datasets.
- Improve response curve estimation and validation.
- Introduce time-dependent forecasting.
- Model uncertainty in conversion rates and revenue per conversion.
- Compare optimization strategies using out-of-sample evaluation.
- Expand dashboard functionality and reporting.
- Introduce additional optimization constraints and business objectives.

## License

This project is available under the MIT License.



import streamlit as st
import pandas as pd
import plotly.express as px

from src.optimization.budget_optimizer import optimize_budget
from src.optimization.risk_optimizer import optimize_risk_adjusted_budget
from src.simulation.monte_carlo import run_monte_carlo
from src.forecasting.kpi_forecaster import forecast_kpis


# Page configuration
st.set_page_config(
    page_title="Marketing Budget Optimization",
    layout="wide",
)

st.title("Marketing Budget Optimization")

# Load data
historical_data = pd.read_csv("data/historical_campaigns.csv")

# Sidebar controls
st.sidebar.header("Configuration")

annual_budget = st.sidebar.number_input(
    "Annual budget",
    min_value=10_000,
    max_value=10_000_000,
    value=500_000,
    step=10_000,
)

risk_aversion = st.sidebar.slider(
    "Risk aversion",
    min_value=0.0,
    max_value=1.0,
    value=0.45,
    step=0.05,
)

monthly_budget = annual_budget / 12

# Run optimization
standard_result = optimize_budget(
    historical_data=historical_data,
    total_budget=monthly_budget,
)

risk_result = optimize_risk_adjusted_budget(
    historical_data=historical_data,
    total_budget=monthly_budget,
    risk_aversion=risk_aversion,
)

# Select allocation
allocation_type = st.sidebar.selectbox(
    "Allocation strategy",
    ["Standard", "Risk-adjusted"],
)

if allocation_type == "Standard":
    allocation = standard_result["allocation"]
else:
    allocation = risk_result["allocation"]

# Run forecasting and simulation
forecast_result = forecast_kpis(
    historical_data=historical_data,
    allocation=allocation,
)

simulation_result = run_monte_carlo(
    historical_data=historical_data,
    allocation=allocation,
)

# KPI overview
st.header("Performance overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Monthly budget",
    f"${monthly_budget:,.0f}",
)

col2.metric(
    "Expected monthly revenue",
    f"${forecast_result['totals']['total_revenue']:,.0f}",
)

col3.metric(
    "Expected ROAS",
    f"{forecast_result['totals']['roas']:.2f}x",
)

col4.metric(
    "CVaR (5%)",
    f"${simulation_result['metrics']['cvar_5']:,.0f}",
)

# Budget allocation
st.header("Budget allocation")

fig = px.bar(
    allocation,
    x="channel",
    y="allocated_budget",
    title="Monthly budget by channel",
)

st.plotly_chart(fig, use_container_width=True)

st.dataframe(
    allocation,
    use_container_width=True,
)

# Forecasting
st.header("KPI Forecast")

st.dataframe(
    forecast_result["forecast"].round(2),
    use_container_width=True,
)

# Monte Carlo simulation
st.header("Revenue risk analysis")

fig = px.histogram(
    simulation_result["simulations"],
    x="revenue",
    nbins=50,
    title="Simulated monthly revenue distribution",
)

st.plotly_chart(fig, use_container_width=True)

# Risk metrics
st.write(simulation_result["metrics"])

# Historical data
with st.expander("Historical campaign data"):
    st.dataframe(historical_data)

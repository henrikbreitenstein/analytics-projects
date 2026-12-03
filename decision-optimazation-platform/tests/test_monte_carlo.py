
import pandas as pd

from src.simulation.monte_carlo import (
    run_monte_carlo,
    DEFAULT_CORRELATION,
)


def test_run_monte_carlo(historical_data, optimized_allocation):
    result = run_monte_carlo(
        historical_data=historical_data,
        allocation=optimized_allocation,
        n_simulations=10_000,
        seed=42,
    )

    simulations = result["simulations"]
    metrics = result["metrics"]
    channel_revenue = result["channel_revenue"]

    # Check simulation output
    assert len(simulations) == 10_000
    assert "revenue" in simulations.columns
    assert "roas" in simulations.columns

    # Check metrics
    assert metrics["simulations"] == 10_000
    assert metrics["total_budget"] > 0
    assert metrics["mean_revenue"] > 0
    assert metrics["median_revenue"] > 0
    assert metrics["std_revenue"] > 0
    assert metrics["var_5"] > 0
    assert metrics["cvar_5"] > 0

    # Check channel-level results
    assert channel_revenue.shape == (10_000, 5)
    assert set(channel_revenue.columns) == set(DEFAULT_CORRELATION.index)

    # CVaR should be lower than or equal to VaR
    assert metrics["cvar_5"] <= metrics["var_5"]

    # ROAS should correspond to revenue divided by budget
    assert (
        metrics["mean_roas"]
        == metrics["mean_revenue"] / metrics["total_budget"]
    )


def test_monte_carlo_reproducibility(historical_data, optimized_allocation):
    result_1 = run_monte_carlo(
        historical_data,
        optimized_allocation,
        n_simulations=1_000,
        seed=42,
    )

    result_2 = run_monte_carlo(
        historical_data,
        optimized_allocation,
        n_simulations=1_000,
        seed=42,
    )

    pd.testing.assert_frame_equal(
        result_1["simulations"],
        result_2["simulations"],
    )


def test_higher_correlation_increases_downside_risk(
    historical_data,
    optimized_allocation,
):
    high_correlation = pd.DataFrame(
        [
            [1.0, 0.8, 0.6, 0.4, 0.5],
            [0.8, 1.0, 0.6, 0.4, 0.5],
            [0.6, 0.6, 1.0, 0.4, 0.5],
            [0.4, 0.4, 0.4, 1.0, 0.6],
            [0.5, 0.5, 0.5, 0.6, 1.0],
        ],
        index=DEFAULT_CORRELATION.index,
        columns=DEFAULT_CORRELATION.columns,
    )

    default_result = run_monte_carlo(
        historical_data,
        optimized_allocation,
        n_simulations=10_000,
        correlation_matrix=DEFAULT_CORRELATION,
        seed=42,
    )

    high_corr_result = run_monte_carlo(
        historical_data,
        optimized_allocation,
        n_simulations=10_000,
        correlation_matrix=high_correlation,
        seed=42,
    )

    # Higher correlation should increase overall revenue volatility
    assert (
        high_corr_result["metrics"]["std_revenue"]
        > default_result["metrics"]["std_revenue"]
    )

    # Higher correlation should generally worsen lower-tail revenue
    assert (
        high_corr_result["metrics"]["cvar_5"]
        < default_result["metrics"]["cvar_5"]
    )

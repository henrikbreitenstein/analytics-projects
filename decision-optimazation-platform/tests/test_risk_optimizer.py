

import numpy as np
import pandas as pd

from src.optimization.risk_optimizer import optimize_risk_adjusted_budget


def test_risk_optimizer_returns_expected_results(
    historical_data,
):
    result = optimize_risk_adjusted_budget(
        historical_data=historical_data,
        total_budget=500_000 / 12,
        risk_aversion=0.45,
        n_simulations=10_000,
        seed=42,
    )

    allocation = result["allocation"]

    # Check returned metrics
    assert result["total_budget"] > 0
    assert result["expected_revenue"] > 0
    assert result["median_revenue"] > 0
    assert result["std_revenue"] > 0
    assert result["var_5"] > 0
    assert result["cvar_5"] > 0
    assert result["expected_roas"] > 0
    assert result["success"]

    # Check allocation structure
    assert len(allocation) == 5
    assert list(allocation.columns) == [
        "channel",
        "allocated_budget",
        "expected_revenue",
        "budget_share",
        "marginal_revenue",
    ]

    assert allocation["channel"].nunique() == 5


def test_risk_optimizer_respects_budget_constraints(
    historical_data,
):
    total_budget = 500_000 / 12
    max_channel_share = 0.50

    result = optimize_risk_adjusted_budget(
        historical_data=historical_data,
        total_budget=total_budget,
        max_channel_share=max_channel_share,
        risk_aversion=0.45,
        seed=42,
    )

    allocation = result["allocation"]

    # Total budget must be allocated
    assert np.isclose(
        allocation["allocated_budget"].sum(),
        total_budget,
    )

    # No channel can exceed its maximum allocation
    assert (
        allocation["allocated_budget"]
        <= total_budget * max_channel_share + 1e-6
    ).all()

    # No negative allocations
    assert (allocation["allocated_budget"] >= 0).all()


def test_risk_optimizer_reproducibility(
    historical_data,
):
    result_1 = optimize_risk_adjusted_budget(
        historical_data=historical_data,
        risk_aversion=0.45,
        n_simulations=1_000,
        seed=42,
    )

    result_2 = optimize_risk_adjusted_budget(
        historical_data=historical_data,
        risk_aversion=0.45,
        n_simulations=1_000,
        seed=42,
    )

    pd.testing.assert_frame_equal(
        result_1["allocation"],
        result_2["allocation"],
    )

    assert np.isclose(
        result_1["expected_revenue"],
        result_2["expected_revenue"],
    )

    assert np.isclose(
        result_1["cvar_5"],
        result_2["cvar_5"],
    )


def test_risk_aversion_changes_objective(
    historical_data,
):
    low_risk = optimize_risk_adjusted_budget(
        historical_data=historical_data,
        risk_aversion=0.0,
        n_simulations=5_000,
        seed=42,
    )

    high_risk = optimize_risk_adjusted_budget(
        historical_data=historical_data,
        risk_aversion=1.0,
        n_simulations=5_000,
        seed=42,
    )

    # The objective should differ between the two risk preferences
    assert not np.isclose(
        low_risk["objective_value"],
        high_risk["objective_value"],
    )

    assert low_risk["risk_aversion"] == 0.0
    assert high_risk["risk_aversion"] == 1.0

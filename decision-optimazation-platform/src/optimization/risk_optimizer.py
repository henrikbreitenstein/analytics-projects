

import numpy as np
import pandas as pd

from scipy.optimize import minimize

from src.optimization.budget_optimizer import estimate_response_curves
from src.simulation.monte_carlo import (
    DEFAULT_UNCERTAINTY,
    DEFAULT_CORRELATION,
)


def optimize_risk_adjusted_budget(
    historical_data: pd.DataFrame,
    total_budget: float = 500_000 / 12,
    max_channel_share: float = 0.50,
    risk_aversion: float = 0.45,
    n_simulations: int = 10_000,
    uncertainty: dict = DEFAULT_UNCERTAINTY,
    correlation_matrix: pd.DataFrame = DEFAULT_CORRELATION,
    seed: int = 42,
) -> dict:

    # Estimate response curves
    curves = estimate_response_curves(historical_data)

    channels = list(curves)
    n_channels = len(channels)

    a = np.array([curves[c]["a"] for c in channels])
    b = np.array([curves[c]["b"] for c in channels])

    sigma = np.array([uncertainty[c] for c in channels])
    correlation = correlation_matrix.loc[channels, channels].to_numpy()

    # Generate correlated random scenarios
    rng = np.random.default_rng(seed)

    shocks = rng.multivariate_normal(
        mean=np.zeros(n_channels),
        cov=correlation,
        size=n_simulations,
    )

    # Mean-one lognormal multipliers
    multipliers = np.exp(
        -0.5 * sigma**2 + shocks * sigma
    )

    # Calculate simulated revenue for a candidate allocation
    def simulate_revenue(spending):
        simulated_a = multipliers * a

        channel_revenue = simulated_a * (
            1 - np.exp(-b * spending)
        )

        return channel_revenue.sum(axis=1)

    # Calculate risk-adjusted objective
    def objective(spending):
        revenue = simulate_revenue(spending)

        mean_revenue = revenue.mean()

        var_5 = np.percentile(revenue, 5)

        cvar_5 = revenue[revenue <= var_5].mean()

        score = (
            (1 - risk_aversion) * mean_revenue
            + risk_aversion * cvar_5
        )

        return -score

    # Initial allocation: equal distribution
    initial_allocation = np.full(
        n_channels,
        total_budget / n_channels,
    )

    # Budget and channel constraints
    constraints = [
        {
            "type": "eq",
            "fun": lambda spending: spending.sum() - total_budget,
        }
    ]

    bounds = [
        (0, total_budget * max_channel_share)
        for _ in channels
    ]

    # Run optimization
    result = minimize(
        objective,
        initial_allocation,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={
            "maxiter": 1000,
            "ftol": 1e-9,
        },
    )

    # Extract optimal allocation
    optimal_spending = result.x

    # Run simulations for optimal allocation
    revenue = simulate_revenue(optimal_spending)

    # Calculate risk metrics
    mean_revenue = revenue.mean()

    median_revenue = np.median(revenue)

    std_revenue = revenue.std()

    var_5 = np.percentile(revenue, 5)

    cvar_5 = revenue[revenue <= var_5].mean()

    expected_roas = mean_revenue / total_budget

    objective_value = -result.fun

    # Create allocation DataFrame
    allocation = pd.DataFrame({
        "channel": channels,
        "allocated_budget": optimal_spending,
        "expected_revenue": (
            a * (1 - np.exp(-b * optimal_spending))
        ),
        "budget_share": optimal_spending / total_budget,
        "marginal_revenue": (
            a * b * np.exp(-b * optimal_spending)
        ),
    })

    allocation = allocation.sort_values(
        "allocated_budget",
        ascending=False,
    ).reset_index(drop=True)

    return {
        "allocation": allocation,
        "total_budget": total_budget,
        "expected_revenue": mean_revenue,
        "median_revenue": median_revenue,
        "std_revenue": std_revenue,
        "var_5": var_5,
        "cvar_5": cvar_5,
        "expected_roas": expected_roas,
        "objective_value": objective_value,
        "risk_aversion": risk_aversion,
        "success": result.success,
        "message": result.message,
    }

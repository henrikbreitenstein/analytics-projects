
import numpy as np
import pandas as pd

from src.optimization.budget_optimizer import estimate_response_curves


DEFAULT_UNCERTAINTY = {
    "Google Ads": 0.15,
    "Facebook": 0.20,
    "LinkedIn": 0.25,
    "Email": 0.10,
    "Referral": 0.15,
}


DEFAULT_CORRELATION = pd.DataFrame(
    [
        [1.0, 0.6, 0.3, 0.1, 0.2],
        [0.6, 1.0, 0.4, 0.2, 0.3],
        [0.3, 0.4, 1.0, 0.2, 0.2],
        [0.1, 0.2, 0.2, 1.0, 0.4],
        [0.2, 0.3, 0.2, 0.4, 1.0],
    ],
    index=[
        "Google Ads", "Facebook", "LinkedIn", "Email", "Referral"
    ],
    columns=[
        "Google Ads", "Facebook", "LinkedIn", "Email", "Referral"
    ],
)


def run_monte_carlo(
    historical_data: pd.DataFrame,
    allocation: pd.DataFrame,
    n_simulations: int = 10_000,
    uncertainty: dict = DEFAULT_UNCERTAINTY,
    correlation_matrix: pd.DataFrame = DEFAULT_CORRELATION,
    seed: int = 42,
) -> dict:

    curves = estimate_response_curves(historical_data)
    channels = list(curves)

    allocation = (
        allocation.set_index("channel")
        .reindex(channels)
    )

    spending = allocation["allocated_budget"].to_numpy()

    a = np.array([curves[c]["a"] for c in channels])
    b = np.array([curves[c]["b"] for c in channels])

    sigma = np.array([uncertainty[c] for c in channels])

    correlation = correlation_matrix.loc[
        channels, channels
    ].to_numpy()

    total_budget = spending.sum()

    # Baseline revenue
    baseline_revenue = (
        a * (1 - np.exp(-b * spending))
    ).sum()

    # Generate correlated random shocks
    rng = np.random.default_rng(seed)

    shocks = rng.multivariate_normal(
        mean=np.zeros(len(channels)),
        cov=correlation,
        size=n_simulations,
    )

    # Generate mean-one lognormal performance multipliers
    multipliers = np.exp(
        -0.5 * sigma**2 + shocks * sigma
    )

    # Simulate channel revenue
    simulated_a = multipliers * a

    simulated_revenue = simulated_a * (
        1 - np.exp(-b * spending)
    )

    total_revenue = simulated_revenue.sum(axis=1)

    simulations = pd.DataFrame({
        "simulation": np.arange(1, n_simulations + 1),
        "revenue": total_revenue,
        "roas": total_revenue / total_budget,
    })

    # Risk metrics
    var_5 = np.percentile(total_revenue, 5)

    cvar_5 = total_revenue[
        total_revenue <= var_5
    ].mean()

    metrics = {
        "simulations": n_simulations,
        "total_budget": total_budget,
        "baseline_revenue": baseline_revenue,
        "mean_revenue": total_revenue.mean(),
        "median_revenue": np.median(total_revenue),
        "std_revenue": total_revenue.std(ddof=1),
        "min_revenue": total_revenue.min(),
        "max_revenue": total_revenue.max(),
        "var_5": var_5,
        "cvar_5": cvar_5,
        "probability_roas_below_1": (
            total_revenue < total_budget
        ).mean(),
        "mean_roas": simulations["roas"].mean(),
    }

    return {
        "simulations": simulations,
        "metrics": metrics,
        "channel_revenue": pd.DataFrame(
            simulated_revenue,
            columns=channels,
        ),
        "correlation_matrix": correlation_matrix,
    }

    metrics = {
        "simulations": n_simulations,
        "total_budget": total_budget,
        "baseline_revenue": baseline_total,
        "mean_revenue": total_revenue.mean(),
        "median_revenue": np.median(total_revenue),
        "std_revenue": total_revenue.std(ddof=1),
        "min_revenue": total_revenue.min(),
        "max_revenue": total_revenue.max(),
        "var_5": var_5,
        "cvar_5": cvar_5,
        "probability_roas_below_1": (
            total_revenue < total_budget
        ).mean(),
        "mean_roas": simulations["roas"].mean(),
    }

    return {
        "simulations": simulations,
        "metrics": metrics,
        "channel_revenue": pd.DataFrame(
            simulated_revenue,
            columns=channels,
        ),
    }

import numpy as np
import pandas as pd

from scipy.optimize import curve_fit, minimize

def estimate_response_curves(
    historical_data: pd.DataFrame,
    saturation_multiplier: float = 2.5,
    ) -> dict:

    curves = {}

    for channel, group in historical_data.groupby('channel'):
        avg_spend = group['spend'].mean()
        avg_revenue = group['revenue'].mean()

        a = avg_revenue * saturation_multiplier
        b = -np.log(1 - avg_revenue/a)/avg_spend

        curves[channel] = {'a': a, 'b': b}

    return curves

def predict_revenue(spend: float, a: float, b: float) -> float:
    return a * (1 - np.exp(-b*spend))

def optimize_budget(
    historical_data: pd.DataFrame,
    total_budget: float = 500_000,
    max_channel_share: float = 0.50,
    response_curves: dict | None = None,
) -> dict:

    curves = (
        response_curves
        if response_curves is not None
        else estimate_response_curves(historical_data)
)
    channels = list(curves)

    a = np.array([curves[c]['a'] for c in channels])
    b = np.array([curves[c]['b'] for c in channels])

    def objective(spending):
        revenue = a * (1-np.exp(-b*spending))
        return -np.sum(revenue)

    result = minimize(
        objective,
        x0=np.full(len(channels), total_budget/len(channels)),
        method='SLSQP',
        bounds = [
            (0, total_budget * max_channel_share)
            for _ in channels
        ],
        constraints=[
            {
                'type': 'eq',
                'fun': lambda spending: np.sum(spending) - total_budget,
            }
        ],
        options={'maxiter': 1000, 'ftol': 1e-8},
    )

    if not result.success:
        raise RuntimeError(f'Optimization failed: {result.message}')

    allocation = pd.DataFrame({
        'channel':channels,
        'allocated_budget': result.x,
        'expected_revenue': a * (1-np.exp(-b*result.x))
    })

    allocation['budget_share'] = (
        allocation['allocated_budget'] / total_budget
    )
    allocation['marginal_revenue'] = (
        a * b * np.exp(-b*result.x)
    )
    
    total_revenue = allocation['expected_revenue'].sum()

    return {
        'allocation' : allocation.sort_values(
            'allocated_budget', ascending=False
        ).reset_index(drop=True),
        'total_budget': total_budget,
        'expected_revenue': total_revenue,
        'expected_roas': total_revenue / total_budget,
        'success': result.success
    }

def compare_strategies(
    historical_data: pd.DataFrame,
    total_budget: float,
    optimized_result: dict,
) -> pd.DataFrame:
    """
    Compare equal, historical, and optimized budget allocations.
    """

    curves = estimate_response_curves(historical_data)
    channels = list(curves)

    # Strategy 1: Equal allocation
    equal_allocation = np.full(
        len(channels),
        total_budget / len(channels)
    )

    # Strategy 2: Historical spending proportions
    historical_spend = (
        historical_data.groupby("channel")["spend"]
        .mean()
        .reindex(channels)
        .to_numpy()
    )

    historical_allocation = (
        historical_spend / historical_spend.sum()
    ) * total_budget

    # Strategy 3: Optimized allocation
    optimized_allocation = (
        optimized_result["allocation"]
        .set_index("channel")
        .reindex(channels)["allocated_budget"]
        .to_numpy()
    )

    strategies = {
        "Equal": equal_allocation,
        "Historical": historical_allocation,
        "Optimized": optimized_allocation,
    }

    results = []

    for strategy, allocation in strategies.items():

        revenue = sum(
            predict_revenue(
                spend,
                curves[channel]["a"],
                curves[channel]["b"]
            )
            for channel, spend in zip(channels, allocation)
        )

        results.append({
            "strategy": strategy,
            "total_budget": allocation.sum(),
            "expected_revenue": revenue,
            "expected_roas": revenue / total_budget,
        })

    comparison = pd.DataFrame(results)

    baseline = comparison.loc[
        comparison["strategy"] == "Equal",
        "expected_revenue"
    ].iloc[0]

    comparison["revenue_improvement_pct"] = (
        (comparison["expected_revenue"] / baseline) - 1
    ) * 100

    return comparison


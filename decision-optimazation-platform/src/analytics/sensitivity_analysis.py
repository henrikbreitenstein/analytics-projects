
import pandas as pd

from src.optimization.budget_optimizer import (
    estimate_response_curves,
    optimize_budget,
)


DEFAULT_VARIATIONS = [-0.20, -0.10, 0.10, 0.20]


def run_sensitivity_analysis(
    historical_data: pd.DataFrame,
    total_budget: float,
    max_channel_share: float = 0.50,
    variations: list = DEFAULT_VARIATIONS,
) -> dict:
    """
    Perform one-at-a-time sensitivity analysis.

    Tests how changes in each channel's a and b parameters
    influence expected revenue and optimal allocation.
    """

    if not variations:
        raise ValueError("At least one variation is required.")

    if any(
        not isinstance(v, (int, float)) or v <= -1
        for v in variations
    ):
        raise ValueError("Variations must be numeric and greater than -1.")

    base_curves = estimate_response_curves(historical_data)

    # Calculate baseline optimization.
    baseline = optimize_budget(
        historical_data=historical_data,
        total_budget=total_budget,
        max_channel_share=max_channel_share,
        response_curves=base_curves,
    )

    baseline_revenue = baseline["expected_revenue"]

    baseline_allocation = (
        baseline["allocation"]
        .set_index("channel")["allocated_budget"]
    )

    results = []
    allocations = {}

    # Test each channel and parameter independently.
    for channel in base_curves:

        for parameter in ["a", "b"]:

            for variation in variations:

                # Copy original curves.
                modified_curves = {
                    name: params.copy()
                    for name, params in base_curves.items()
                }

                # Modify only one parameter of one channel.
                original_value = base_curves[channel][parameter]

                modified_curves[channel][parameter] = (
                    original_value * (1 + variation)
                )

                # Re-optimize using modified assumptions.
                result = optimize_budget(
                    historical_data=historical_data,
                    total_budget=total_budget,
                    max_channel_share=max_channel_share,
                    response_curves=modified_curves,
                )

                revenue = result["expected_revenue"]

                revenue_change = (
                    (revenue / baseline_revenue) - 1
                ) * 100

                allocation = (
                    result["allocation"]
                    .set_index("channel")["allocated_budget"]
                )

                allocation_change = (
                    allocation - baseline_allocation
                )

                allocation_key = (
                    channel,
                    parameter,
                    variation,
                )

                allocations[allocation_key] = allocation_change

                results.append({
                    "channel": channel,
                    "parameter": parameter,
                    "variation": variation,
                    "expected_revenue": revenue,
                    "revenue_change_pct": revenue_change,
                    "expected_roas": result["expected_roas"],
                    "channel_budget": allocation[channel],
                    "channel_budget_change": allocation_change[channel],
                    "total_allocation_change": (
                        allocation_change.abs().sum() / 2
                    ),
                })

    sensitivity_df = pd.DataFrame(results)

    return {
        "baseline": baseline,
        "results": sensitivity_df,
        "allocations": allocations,
    }

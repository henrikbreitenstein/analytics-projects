import pandas as pd

from src.optimization.budget_optimizer import (
    estimate_response_curves,
    optimize_budget,
)


SCENARIOS = {
    "Optimistic": {
        "Google Ads": 0.25,
        "Facebook": 0.30,
        "LinkedIn": 0.10,
        "Email": 0.15,
        "Referral": 0.20,
    },
    "Base": {
        "Google Ads": 0.00,
        "Facebook": 0.00,
        "LinkedIn": 0.00,
        "Email": 0.00,
        "Referral": 0.00,
    },
    "Pessimistic": {
        "Google Ads": -0.10,
        "Facebook": -0.25,
        "LinkedIn": -0.15,
        "Email": -0.05,
        "Referral": -0.10,
    },
}


def run_scenario_analysis(
    historical_data: pd.DataFrame,
    total_budget: float,
    max_channel_share: float = 0.50,
    scenarios: dict = SCENARIOS,
) -> dict:
    """
    Optimize marketing allocation under channel-specific scenarios.

    Each scenario adjusts the maximum revenue potential (a)
    independently for each channel.
    """

    if not scenarios:
        raise ValueError("At least one scenario is required.")

    base_curves = estimate_response_curves(historical_data)
    channels = set(base_curves)

    scenario_results = {}
    summary = []

    for scenario_name, adjustments in scenarios.items():

        if set(adjustments) != channels:
            raise ValueError(
                f"{scenario_name}: adjustments must contain "
                f"exactly these channels: {sorted(channels)}"
            )

        for channel, adjustment in adjustments.items():
            if not isinstance(adjustment, (int, float)):
                raise ValueError(
                    f"Invalid adjustment for {channel}"
                )

            if not -1 < adjustment:
                raise ValueError(
                    f"Adjustment for {channel} must be greater than -1."
                )

        # Create scenario-specific response curves.
        scenario_curves = {
            channel: {
                "a": params["a"] * (1 + adjustments[channel]),
                "b": params["b"],
            }
            for channel, params in base_curves.items()
        }

        # Optimize independently for this scenario.
        result = optimize_budget(
            historical_data=historical_data,
            total_budget=total_budget,
            max_channel_share=max_channel_share,
            response_curves=scenario_curves,
        )

        scenario_results[scenario_name] = result

        summary.append({
            "scenario": scenario_name,
            "total_budget": total_budget,
            "expected_revenue": result["expected_revenue"],
            "expected_roas": result["expected_roas"],
        })

    summary_df = pd.DataFrame(summary)

    return {
        "summary": summary_df,
        "results": scenario_results,
    }

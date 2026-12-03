
from pathlib import Path

import pandas as pd

from src.analytics.sensitivity_analysis import (
    run_sensitivity_analysis,
)


project_root = Path(__file__).resolve().parents[1]
data_path = project_root / "data" / "historical_campaigns.csv"

historical_data = pd.read_csv(data_path)

annual_budget = 500_000
monthly_budget = annual_budget / 12

results = run_sensitivity_analysis(
    historical_data=historical_data,
    total_budget=monthly_budget,
)

print("\nBaseline results:")
print(
    f"Expected revenue: "
    f"${results['baseline']['expected_revenue']:,.2f}"
)

print("\nSensitivity results:")

print(
    results["results"][
        [
            "channel",
            "parameter",
            "variation",
            "revenue_change_pct",
            "expected_roas",
            "channel_budget_change",
        ]
    ].round(3).to_string(index=False)
)

# Validation
sensitivity = results["results"]

assert len(sensitivity) == 40  # 5 channels * 2 parameters * 4 variations

assert sensitivity["revenue_change_pct"].notna().all()

assert sensitivity["expected_revenue"].gt(0).all()

assert (
    results["baseline"]["allocation"]["allocated_budget"].sum()
    - monthly_budget
).__abs__() < 1e-3

print("\nAll sensitivity checks passed.")

sensitivity = results["results"]

ranking = (
    sensitivity
    .groupby(["channel", "parameter"])
    ["revenue_change_pct"]
    .apply(lambda x: x.abs().max())
    .sort_values(ascending=False)
    .reset_index(name="maximum_revenue_impact_pct")
)

print("\nParameter sensitivity ranking:")
print(ranking.round(3).to_string(index=False))


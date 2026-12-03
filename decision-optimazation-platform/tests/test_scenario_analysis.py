from pathlib import Path

import pandas as pd

from src.analytics.scenario_analysis import run_scenario_analysis


project_root = Path(__file__).resolve().parents[1]
data_path = project_root / "data" / "historical_campaigns.csv"

historical_data = pd.read_csv(data_path)

annual_budget = 500_000
monthly_budget = annual_budget / 12

results = run_scenario_analysis(
    historical_data=historical_data,
    total_budget=monthly_budget,
)

print("\nScenario comparison:")
print(results["summary"].round(3).to_string(index=False))

for scenario, result in results["results"].items():
    print(f"\n{scenario} allocation:")
    print(
        result["allocation"][
            ["channel", "allocated_budget", "expected_revenue"]
        ].round(2).to_string(index=False)
    )

# Validate scenario results

summary = results["summary"]

assert len(summary) == 3

for scenario, result in results["results"].items():

    allocation = result["allocation"]

    # Budget constraint
    assert abs(
        allocation["allocated_budget"].sum() - monthly_budget
    ) < 1e-3

    # Non-negative spending
    assert (allocation["allocated_budget"] >= -1e-6).all()

    # Maximum channel allocation
    assert (
        allocation["allocated_budget"]
        <= monthly_budget * 0.50 + 1e-3
    ).all()

    assert len(allocation) == 5

print("\nAll scenario checks passed.")


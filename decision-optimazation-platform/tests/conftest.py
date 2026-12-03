

import pytest

from src.data.generate_data import generate_data
from src.optimization.budget_optimizer import optimize_budget


@pytest.fixture
def historical_data():
    return generate_data()


@pytest.fixture
def optimized_allocation(historical_data):
    result = optimize_budget(
        historical_data=historical_data,
        total_budget=500_000 / 12,
    )

    return result["allocation"]

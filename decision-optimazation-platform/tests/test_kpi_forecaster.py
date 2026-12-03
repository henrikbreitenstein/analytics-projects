
import numpy as np

from src.forecasting.kpi_forecaster import (
    estimate_funnel_parameters,
    predict_impressions,
    forecast_kpis,
)


def test_estimate_funnel_parameters(historical_data):
    parameters = estimate_funnel_parameters(historical_data)

    assert len(parameters) == 5

    for channel, params in parameters.items():
        assert params["a"] > 0
        assert params["b"] > 0
        assert 0 < params["ctr"] < 1
        assert 0 < params["conversion_rate"] < 1
        assert params["revenue_per_conversion"] > 0


def test_predict_impressions():
    spend = 10_000
    a = 50_000
    b = 0.0001

    impressions = predict_impressions(spend, a, b)

    expected = a * (1 - np.exp(-b * spend))

    assert np.isclose(impressions, expected)
    assert 0 < impressions < a


def test_forecast_kpis(historical_data, optimized_allocation):
    result = forecast_kpis(
        historical_data=historical_data,
        allocation=optimized_allocation,
    )

    forecast = result["forecast"]
    totals = result["totals"]

    expected_columns = [
        "channel",
        "spend",
        "impressions",
        "clicks",
        "conversions",
        "revenue",
        "ctr",
        "conversion_rate",
        "cpc",
        "cpa",
        "roas",
    ]

    assert list(forecast.columns) == expected_columns
    assert len(forecast) == 5

    # Check positive predictions
    assert (forecast["impressions"] > 0).all()
    assert (forecast["clicks"] > 0).all()
    assert (forecast["conversions"] > 0).all()
    assert (forecast["revenue"] > 0).all()

    # Check funnel consistency
    assert (
        forecast["clicks"] <= forecast["impressions"]
    ).all()

    assert (
        forecast["conversions"] <= forecast["clicks"]
    ).all()

    # Check funnel calculations
    assert np.allclose(
        forecast["clicks"],
        forecast["impressions"] * forecast["ctr"],
    )

    assert np.allclose(
        forecast["conversions"],
        forecast["clicks"] * forecast["conversion_rate"],
    )

    # Check cost and return metrics
    assert np.allclose(
        forecast["cpc"],
        forecast["spend"] / forecast["clicks"],
    )

    assert np.allclose(
        forecast["cpa"],
        forecast["spend"] / forecast["conversions"],
    )

    assert np.allclose(
        forecast["roas"],
        forecast["revenue"] / forecast["spend"],
    )

    # Check aggregate totals
    assert np.isclose(
        totals["total_spend"],
        optimized_allocation["allocated_budget"].sum(),
    )

    assert np.isclose(
        totals["total_impressions"],
        forecast["impressions"].sum(),
    )

    assert np.isclose(
        totals["total_clicks"],
        forecast["clicks"].sum(),
    )

    assert np.isclose(
        totals["total_conversions"],
        forecast["conversions"].sum(),
    )

    assert np.isclose(
        totals["total_revenue"],
        forecast["revenue"].sum(),
    )


def test_funnel_rates_remain_consistent(
    historical_data,
    optimized_allocation,
):
    result = forecast_kpis(
        historical_data=historical_data,
        allocation=optimized_allocation,
    )

    forecast = result["forecast"]
    parameters = result["parameters"]

    for _, row in forecast.iterrows():
        channel = row["channel"]

        # CTR should match the estimated channel CTR
        assert np.isclose(
            row["ctr"],
            parameters[channel]["ctr"],
        )

        # Conversion rate should match the estimated channel rate
        assert np.isclose(
            row["conversion_rate"],
            parameters[channel]["conversion_rate"],
        )

        # Revenue should match conversions times revenue per conversion
        expected_revenue = (
            row["conversions"]
            * parameters[channel]["revenue_per_conversion"]
        )

        assert np.isclose(
            row["revenue"],
            expected_revenue,
        )


def test_higher_spend_increases_funnel_metrics(historical_data):
    parameters = estimate_funnel_parameters(historical_data)

    for channel, params in parameters.items():
        low_spend = 1_000
        high_spend = 10_000

        low_impressions = predict_impressions(
            low_spend,
            params["a"],
            params["b"],
        )

        high_impressions = predict_impressions(
            high_spend,
            params["a"],
            params["b"],
        )

        assert high_impressions > low_impressions

        low_clicks = low_impressions * params["ctr"]
        high_clicks = high_impressions * params["ctr"]

        low_conversions = low_clicks * params["conversion_rate"]
        high_conversions = high_clicks * params["conversion_rate"]

        assert high_clicks > low_clicks
        assert high_conversions > low_conversions

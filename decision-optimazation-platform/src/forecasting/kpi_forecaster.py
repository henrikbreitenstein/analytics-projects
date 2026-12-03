
import numpy as np
import pandas as pd


def estimate_funnel_parameters(
    historical_data: pd.DataFrame,
    saturation_multiplier: float = 2.5,
) -> dict:

    parameters = {}

    for channel, group in historical_data.groupby("channel"):

        avg_spend = group["spend"].mean()
        avg_impressions = group["impressions"].mean()

        # Estimate impressions response curve
        a = avg_impressions * saturation_multiplier

        b = (
            -np.log(1 - avg_impressions / a)
            / avg_spend
        )

        # Estimate funnel conversion rates
        ctr = group["clicks"].sum() / group["impressions"].sum()

        conversion_rate = (
            group["conversions"].sum()
            / group["clicks"].sum()
        )

        revenue_per_conversion = (
            group["revenue"].sum()
            / group["conversions"].sum()
        )

        parameters[channel] = {
            "a": a,
            "b": b,
            "ctr": ctr,
            "conversion_rate": conversion_rate,
            "revenue_per_conversion": revenue_per_conversion,
        }

    return parameters


def predict_impressions(
    spend: float,
    a: float,
    b: float,
) -> float:

    return a * (1 - np.exp(-b * spend))


def forecast_kpis(
    historical_data: pd.DataFrame,
    allocation: pd.DataFrame,
    saturation_multiplier: float = 2.5,
) -> dict:

    parameters = estimate_funnel_parameters(
        historical_data,
        saturation_multiplier,
    )

    forecast = []

    for _, row in allocation.iterrows():

        channel = row["channel"]
        spend = row["allocated_budget"]

        params = parameters[channel]

        # Funnel calculations
        impressions = predict_impressions(
            spend,
            params["a"],
            params["b"],
        )

        clicks = impressions * params["ctr"]

        conversions = clicks * params["conversion_rate"]

        revenue = (
            conversions * params["revenue_per_conversion"]
        )

        # Derived KPIs
        ctr = clicks / impressions

        conversion_rate = conversions / clicks

        cpc = spend / clicks

        cpa = spend / conversions

        roas = revenue / spend

        forecast.append({
            "channel": channel,
            "spend": spend,
            "impressions": impressions,
            "clicks": clicks,
            "conversions": conversions,
            "revenue": revenue,
            "ctr": ctr,
            "conversion_rate": conversion_rate,
            "cpc": cpc,
            "cpa": cpa,
            "roas": roas,
        })

    forecast_df = pd.DataFrame(forecast)

    # Aggregate results
    totals = {
        "total_spend": forecast_df["spend"].sum(),
        "total_impressions": forecast_df["impressions"].sum(),
        "total_clicks": forecast_df["clicks"].sum(),
        "total_conversions": forecast_df["conversions"].sum(),
        "total_revenue": forecast_df["revenue"].sum(),
    }

    # Aggregate KPIs
    totals["ctr"] = (
        totals["total_clicks"]
        / totals["total_impressions"]
    )

    totals["conversion_rate"] = (
        totals["total_conversions"]
        / totals["total_clicks"]
    )

    totals["cpc"] = (
        totals["total_spend"]
        / totals["total_clicks"]
    )

    totals["cpa"] = (
        totals["total_spend"]
        / totals["total_conversions"]
    )

    totals["roas"] = (
        totals["total_revenue"]
        / totals["total_spend"]
    )

    return {
        "forecast": forecast_df,
        "totals": totals,
        "parameters": parameters,
    }

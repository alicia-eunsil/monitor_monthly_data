from __future__ import annotations

import pandas as pd

from src.core.formatters import fmt_period
from src.features.new_history import collect_new_events
from src.features.streak_utils import current_streak_length
from src.transform import build_stats

SERIES_KEYS = ["region_name", "indicator_name", "category_name"]
PERIOD_MONTHS = {"M": 1, "Q": 3, "H": 6}
TOTAL_CATEGORIES = {"계", "합계", "전체", "총계"}


def build_gyeonggi_annual_trend(history: pd.DataFrame, table_id: str) -> dict:
    frame = history[history["region_name"].eq("경기도")].copy()
    frame["year"] = frame["period"].dt.year
    frame["month"] = frame["period"].dt.month
    latest = frame["period"].max()
    annual_series = []
    for (indicator, unit), series in frame.groupby(["indicator_name", "unit"], sort=True):
        yearly = []
        for year, observations in series.groupby("year", sort=True):
            months = observations["month"].sort_values().tolist()
            matching = series[series["year"].eq(year - 1) & series["month"].isin(months)]
            average = round(float(observations["value"].mean()), 3)
            yearly.append({
                "year": int(year),
                "months": months,
                "full_year": months == list(range(1, 13)),
                "monthly_mean": average,
                "mean_change_vs_same_months_last_year": (
                    round(float(observations["value"].mean() - matching["value"].mean()), 3)
                    if sorted(matching["month"]) == months else None
                ),
            })
        annual_series.append({"indicator": indicator, "unit": unit, "years": yearly})
    return {
        "source_table": table_id,
        "region": "경기도",
        "first_period": fmt_period(frame["period"].min(), "M"),
        "latest_period": fmt_period(latest, "M"),
        "aggregation": "arithmetic_mean_of_available_monthly_observations",
        "series": annual_series,
    }


def add_comparisons(history: pd.DataFrame, frequency: str) -> pd.DataFrame:
    enriched = history.copy()
    series = history.set_index(SERIES_KEYS + ["period"])
    offsets = [months for months in (3, 6, 12) if months % PERIOD_MONTHS[frequency] == 0]
    for months in offsets:
        previous_dates = enriched["period"] - pd.DateOffset(months=months)
        previous_keys = pd.MultiIndex.from_arrays([*(enriched[key] for key in SERIES_KEYS), previous_dates])
        prior = series["value"].reindex(previous_keys).set_axis(enriched.index)
        prior_unit = series["unit"].reindex(previous_keys).set_axis(enriched.index)
        prior = prior.where(enriched["unit"].eq(prior_unit))
        enriched[f"change_{months}m"] = enriched["value"] - prior
        enriched[f"change_{months}m_pct"] = (enriched["value"] / prior.where(prior.ne(0)) - 1) * 100
    enriched["yoy_abs"] = enriched["change_12m"]
    enriched["yoy_pct"] = enriched["change_12m_pct"]

    share_keys = ["region_name", "indicator_name", "period", "unit"]
    is_total = enriched["category_name"].str.replace(" ", "", regex=False).isin(TOTAL_CATEGORIES)
    is_count = ~enriched["unit"].str.contains(r"[%％]") & enriched["unit"].ne("")
    totals = enriched.loc[is_total & is_count].groupby(share_keys)["value"].agg(["size", "first"])
    totals = totals["first"].where(totals["size"].eq(1) & totals["first"].gt(0))
    denominator = totals.reindex(pd.MultiIndex.from_frame(enriched[share_keys])).set_axis(enriched.index)
    enriched["share_pct"] = (enriched["value"] / denominator * 100).where(
        ~is_total & enriched["category_name"].ne("") & enriched["value"].between(0, denominator)
    )
    shares = enriched.set_index(SERIES_KEYS + ["period"])["share_pct"]
    previous_keys = pd.MultiIndex.from_arrays(
        [*(enriched[key] for key in SERIES_KEYS), enriched["period"] - pd.DateOffset(years=1)]
    )
    enriched["share_yoy_pp"] = enriched["share_pct"] - shares.reindex(previous_keys).set_axis(enriched.index)
    return enriched


def build_summary(history: pd.DataFrame, frequency: str, dataset_key: str) -> dict:
    latest = history["period"].max()
    summary = {
        "latest_period": fmt_period(latest, frequency),
        "year_ago_period": fmt_period(latest - pd.DateOffset(years=1), frequency),
        "frequency": frequency,
        "series": [],
    }
    present = history.loc[history["period"].eq(latest), SERIES_KEYS]
    current_series = history.merge(present, on=SERIES_KEYS, validate="many_to_one")
    for names, frame in current_series.groupby(SERIES_KEYS, sort=True):
        frame = frame.sort_values("period")
        row = frame.iloc[-1]
        stats = build_stats(frame)
        same_unit = frame[frame["unit"].eq(row["unit"])]
        first = same_unit.iloc[0]
        complete_dates = pd.date_range(
            start=frame["period"].min(), end=latest,
            freq=pd.DateOffset(months=PERIOD_MONTHS[frequency]),
        )
        adjacent_changes = same_unit.set_index("period")["value"].reindex(complete_dates).diff()
        summary["series"].append({
            **dict(zip(SERIES_KEYS, names)),
            "unit": row["unit"],
            "value": row["value"],
            "yoy_abs": row["yoy_abs"],
            "yoy_pct": row["yoy_pct"],
            "changes": {
                f"{months}m": {
                    "period": fmt_period(latest - pd.DateOffset(months=months), frequency),
                    "absolute": row[f"change_{months}m"],
                    "percent": row[f"change_{months}m_pct"],
                }
                for months in (3, 6, 12) if f"change_{months}m" in row
            },
            "share_pct": row["share_pct"],
            "share_yoy_pp": row["share_yoy_pp"],
            "first_comparable_period": fmt_period(first["period"], frequency),
            "first_comparable_value": first["value"],
            "change_since_first": row["value"] - first["value"],
            "rising_periods": current_streak_length(adjacent_changes, positive=True),
            "falling_periods": current_streak_length(adjacent_changes, positive=False),
            "extremes": {key: value for key, value in stats.items() if "_all_" in key or "_5y_" in key},
        })
    events = collect_new_events(current_series)
    summary["new_records"] = events[events["기준월_ts"].eq(latest)].to_dict("records")
    if dataset_key == "activity" and frequency == "H":
        from src.features.insights import compute_rate_factor_decomposition

        summary["rate_factor_decomposition"] = []
        year_pair = history[history["period"].isin([latest, latest - pd.DateOffset(years=1)])]
        for region in sorted(year_pair.loc[year_pair["period"].eq(latest), "region_name"].unique()):
            if year_pair.loc[year_pair["region_name"].eq(region), "period"].nunique() != 2:
                continue
            factors, metadata = compute_rate_factor_decomposition(year_pair, region)
            if metadata["ok"]:
                summary["rate_factor_decomposition"].extend(
                    {"region_name": region, **record}
                    for record in factors.dropna(subset=["지표 증감(%p)", "분자 영향(%p)", "분모 영향(%p)"]).to_dict("records")
                )
    return summary

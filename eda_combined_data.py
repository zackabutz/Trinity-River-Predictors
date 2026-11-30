#!/usr/bin/env python3
"""Explore joined USGS flow, local NOAA weather, and four headwater rain gauges.

Writes un-imputed forecast rows, descriptive CSV tables, and PNG figures.
Target-related correlations use training dates by default.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from compare_headwater_weather import FORKS, load_rain, rain_features
from train_models import FEATURES, assign_splits, build_examples, number, read_csv, save_csv

SITE_NAMES = {"08062500": "Rosser", "08062700": "Trinidad", "08066250": "Goodrich"}
SOURCES = ("local", *FORKS)
RAIN_SUFFIXES = ("prcp_mm", "prcp_lag_1d_mm", "prcp_sum_3d_mm", "prcp_sum_7d_mm")
HEADWATER_FEATURES = [f"{fork}_{suffix}" for fork in FORKS for suffix in RAIN_SUFFIXES]
FEATURE_COLUMNS = FEATURES + HEADWATER_FEATURES
SELECTED_WEATHER = ["prcp_mm", "tmax_c", "tmin_c"] + [
    f"{fork}_prcp_mm" for fork in FORKS]
SPLITS = ("train", "validation", "test")
COLORS = {"local": "#444444", "west": "#0072B2", "clear": "#E69F00",
          "elm": "#009E73", "east": "#CC79A7"}


def as_float(value) -> float:
    result = number(value)
    return result if result is not None else math.nan


def describe(values) -> dict:
    values = np.asarray(values, dtype=float)
    valid = values[np.isfinite(values)]
    if not len(valid):
        return {"n_present": 0, "n_missing": len(values), "missing_pct": 100.0,
                "mean": "", "p05": "", "median": "", "p95": "", "max": "", "zero_pct_present": ""}
    return {"n_present": len(valid), "n_missing": len(values) - len(valid),
            "missing_pct": 100 * (len(values) - len(valid)) / len(values),
            "mean": float(np.mean(valid)), "p05": float(np.quantile(valid, 0.05)),
            "median": float(np.median(valid)), "p95": float(np.quantile(valid, 0.95)),
            "max": float(np.max(valid)), "zero_pct_present": float(100 * np.mean(valid == 0))}


def pearson(x, y):
    pairs = [(a, b) for a, b in zip(x, y) if math.isfinite(a) and math.isfinite(b)]
    if len(pairs) < 3:
        return len(pairs), ""
    a, b = np.asarray(pairs, dtype=float).T
    if np.std(a) == 0 or np.std(b) == 0:
        return len(pairs), ""
    return len(pairs), float(np.corrcoef(a, b)[0, 1])


def combined_rows(raw_dir: Path, rain, start: date, end: date, train_end: str, val_end: str):
    rows = [row for row in build_examples(raw_dir)
            if start <= date.fromisoformat(row["feature_date"]) <= end]
    if not rows:
        raise ValueError("No forecast rows found for the selected period")
    assign_splits(rows, train_end, val_end)
    for row in rows:
        day = date.fromisoformat(row["feature_date"])
        for fork in FORKS:
            for suffix, value in zip(RAIN_SUFFIXES, rain_features(rain[fork], day)):
                row[f"{fork}_{suffix}"] = value
    return rows


def make_tables(rows, analysis_rows, local_rain, rain, max_lag, feature_columns=None):
    feature_columns = FEATURE_COLUMNS if feature_columns is None else feature_columns
    split_summary, feature_summary, monthly_summary = [], [], []
    lag_rows, rain_corr_rows = [], []
    for site in sorted({row["site_number"] for row in rows}):
        site_rows = [row for row in rows if row["site_number"] == site]
        exploratory = [row for row in analysis_rows if row["site_number"] == site]
        for split in SPLITS:
            group = [row for row in site_rows if row["split"] == split]
            if not group:
                continue
            flow = describe([as_float(row["target_flow_cfs"]) for row in group])
            split_summary.append({"site_number": site, "site_name": SITE_NAMES.get(site, site),
                                  "split": split, "rows": len(group),
                                  "first_target_date": min(row["target_date"] for row in group),
                                  "last_target_date": max(row["target_date"] for row in group),
                                  "target_mean_cfs": flow["mean"], "target_median_cfs": flow["median"],
                                  "target_p95_cfs": flow["p95"], "target_max_cfs": flow["max"]})
            for feature in feature_columns:
                feature_summary.append({"site_number": site, "split": split,
                                        "feature": feature, "rows": len(group),
                                        **describe([as_float(row.get(feature)) for row in group])})

        for month in range(1, 13):
            group = [row for row in exploratory if date.fromisoformat(row["feature_date"]).month == month]
            if not group:
                continue
            result = {"site_number": site, "month": month, "rows": len(group),
                      "median_next_day_flow_cfs": describe([
                          as_float(row["target_flow_cfs"]) for row in group])["median"]}
            for source in SOURCES:
                key = "prcp_mm" if source == "local" else f"{source}_prcp_mm"
                result[f"{source}_mean_prcp_mm"] = describe([
                    as_float(row.get(key)) for row in group])["mean"]
            monthly_summary.append(result)

        for source in SOURCES:
            observations = local_rain[site] if source == "local" else rain[source]
            for lag in range(max_lag + 1):
                rainfall = [as_float(observations.get(
                    date.fromisoformat(row["feature_date"]) - timedelta(days=lag)))
                    for row in exploratory]
                change = [as_float(row["target_flow_cfs"]) - as_float(row["flow_today_cfs"])
                          for row in exploratory]
                level = [as_float(row["target_flow_cfs"]) for row in exploratory]
                n_change, corr_change = pearson(rainfall, change)
                _, corr_level = pearson(rainfall, level)
                lag_rows.append({"site_number": site, "source": source,
                                 "rain_lag_days": lag, "n_pairs": n_change,
                                 "pearson_next_day_flow_change": corr_change,
                                 "pearson_next_day_flow_level": corr_level})
        for i, first in enumerate(SOURCES):
            for second in SOURCES[i:]:
                a = [as_float((local_rain[site] if first == "local" else rain[first]).get(
                    date.fromisoformat(row["feature_date"]))) for row in exploratory]
                b = [as_float((local_rain[site] if second == "local" else rain[second]).get(
                    date.fromisoformat(row["feature_date"]))) for row in exploratory]
                n, correlation = pearson(a, b)
                rain_corr_rows.append({"site_number": site, "source_a": first,
                                       "source_b": second, "n_pairs": n,
                                       "pearson_daily_rain": correlation})
    return split_summary, feature_summary, monthly_summary, lag_rows, rain_corr_rows


def plots(output: Path, rows, feature_summary, monthly_summary, lag_rows, rain_corr_rows,
          selected_weather=None):
    selected_weather = SELECTED_WEATHER if selected_weather is None else selected_weather
    os.environ.setdefault("MPLCONFIGDIR", str(output / ".mplconfig"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sites = sorted({row["site_number"] for row in rows})
    fig, axes = plt.subplots(len(sites), 1, figsize=(12, 9), sharex=True, constrained_layout=True)
    for ax, site in zip(np.atleast_1d(axes), sites):
        group = sorted((row for row in rows if row["site_number"] == site),
                       key=lambda row: row["target_date"])
        ax.plot([date.fromisoformat(row["target_date"]) for row in group],
                [as_float(row["target_flow_cfs"]) for row in group], lw=0.55, color="#0072B2")
        ax.set_title(f"{SITE_NAMES.get(site, site)} ({site})")
        ax.set_ylabel("Next-day flow (cfs)")
        for boundary in (date(2019, 9, 22), date(2022, 11, 11)):
            ax.axvline(boundary, color="#D55E00", ls="--", lw=0.8)
    axes[-1].set_xlabel("Target date; dashed lines mark split boundaries")
    fig.savefig(output / "flow_timeseries.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(sites), figsize=(13, 4), constrained_layout=True)
    for ax, site in zip(np.atleast_1d(axes), sites):
        for split, color in (("train", "#0072B2"), ("validation", "#E69F00"), ("test", "#009E73")):
            values = [math.log1p(as_float(row["target_flow_cfs"])) for row in rows
                      if row["site_number"] == site and row["split"] == split]
            ax.hist(values, bins=35, density=True, histtype="step", lw=1.5, color=color,
                    label=split)
        ax.set_title(SITE_NAMES.get(site, site))
        ax.set_xlabel("log(1 + next-day flow in cfs)")
    axes[0].set_ylabel("Density")
    axes[-1].legend(frameon=False)
    fig.savefig(output / "flow_distributions_by_split.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(len(sites), 2, figsize=(13, 9), sharex=True, constrained_layout=True)
    for i, site in enumerate(sites):
        group = sorted((row for row in monthly_summary if row["site_number"] == site),
                       key=lambda row: row["month"])
        months = [row["month"] for row in group]
        axes[i, 0].plot(months, [row["median_next_day_flow_cfs"] for row in group],
                        marker="o", color="#0072B2")
        axes[i, 0].set_ylabel(f"{SITE_NAMES.get(site, site)}\nMedian flow (cfs)")
        for source in SOURCES:
            axes[i, 1].plot(months, [row[f"{source}_mean_prcp_mm"] for row in group],
                            marker=".", label=source, color=COLORS[source])
        axes[i, 1].set_ylabel("Mean daily rain (mm)")
    axes[0, 0].set_title("Next-day flow by feature month")
    axes[0, 1].set_title("Rainfall by feature month")
    axes[-1, 0].set_xlabel("Month")
    axes[-1, 1].set_xlabel("Month")
    axes[0, 1].legend(ncol=5, fontsize=8, frameon=False)
    fig.savefig(output / "monthly_flow_and_rainfall.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(sites), figsize=(14, 4), sharey=True, constrained_layout=True)
    for ax, site in zip(np.atleast_1d(axes), sites):
        group = [row for row in feature_summary if row["site_number"] == site
                 and row["split"] == "train" and row["feature"] in selected_weather]
        values = {row["feature"]: row["missing_pct"] for row in group}
        ax.barh(range(len(selected_weather)), [values.get(feature, 0) for feature in selected_weather],
                color="#0072B2")
        ax.set_yticks(range(len(selected_weather)), selected_weather)
        ax.invert_yaxis()
        ax.set_xlabel("Missing training rows (%)")
        ax.set_title(SITE_NAMES.get(site, site))
    fig.savefig(output / "weather_missingness.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(len(sites), 1, figsize=(11, 9), sharex=True, constrained_layout=True)
    for ax, site in zip(np.atleast_1d(axes), sites):
        for source in SOURCES:
            group = sorted((row for row in lag_rows if row["site_number"] == site
                            and row["source"] == source), key=lambda row: row["rain_lag_days"])
            ax.plot([row["rain_lag_days"] for row in group],
                    [as_float(row["pearson_next_day_flow_change"]) for row in group],
                    marker=".", label=source, color=COLORS[source])
        ax.axhline(0, color="#888888", lw=0.7)
        ax.set_title(SITE_NAMES.get(site, site))
        ax.set_ylabel("Pearson r with next-day flow change")
    axes[-1].set_xlabel("Rainfall lag before feature date (days)")
    axes[0].legend(ncol=5, fontsize=8, frameon=False)
    fig.savefig(output / "rainfall_lag_correlations.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(sites), figsize=(13, 4), constrained_layout=True)
    for ax, site in zip(np.atleast_1d(axes), sites):
        matrix = np.full((len(SOURCES), len(SOURCES)), np.nan)
        for row in rain_corr_rows:
            if row["site_number"] != site:
                continue
            i, j = SOURCES.index(row["source_a"]), SOURCES.index(row["source_b"])
            matrix[i, j] = matrix[j, i] = as_float(row["pearson_daily_rain"])
        image = ax.imshow(matrix, vmin=-1, vmax=1, cmap="coolwarm")
        ax.set_xticks(range(len(SOURCES)), SOURCES, rotation=45, ha="right")
        ax.set_yticks(range(len(SOURCES)), SOURCES)
        ax.set_title(SITE_NAMES.get(site, site))
    fig.colorbar(image, ax=axes, label="Pearson r")
    fig.savefig(output / "rainfall_source_correlations.png", dpi=160)
    plt.close(fig)


def report(output, rows, stations, split_summary, lag_rows, analysis_split):
    lines = ["# Combined-data exploratory analysis", "",
             f"Analysis split for rainfall relationships: **{analysis_split}**. The combined CSV and",
             "split/feature summaries include all available forecast rows. Values are **not imputed**.", "",
             "Each row uses flow and weather dated through its feature date to describe next-day",
             "USGS daily mean flow. Rainfall-to-flow correlations are descriptive, not causal;",
             "station observation times and runoff travel times may differ.", "",
             "## Row counts and flow", "",
             "| Gage | Split | Rows | Median next-day cfs | 95th percentile cfs |",
             "|---|---|---:|---:|---:|"]
    for row in split_summary:
        lines.append(f"| {row['site_name']} | {row['split']} | {row['rows']:,} | "
                     f"{row['target_median_cfs']:,.0f} | {row['target_p95_cfs']:,.0f} |")
    lines.extend(["", "## Headwater stations", "",
                  "| Fork | Station | Distance from approximate source | Precipitation coverage |",
                  "|---|---|---:|---:|"])
    for row in stations:
        lines.append(f"| {row['fork']} | {row['station_name']} ({row['station_id']}) | "
                     f"{row['distance_to_source_km']:.1f} km | "
                     f"{100 * row['prcp_coverage']:.1f}% |")
    lines.extend(["", "## Strongest observed rainfall-lag correlations", "",
                  "The table reports the largest absolute Pearson correlation with next-day",
                  "**flow change** for each rainfall source, among lags 0 through the requested",
                  "maximum. This is exploratory and does not establish a useful forecast feature.", "",
                  "| Gage | Rain source | Lag (days) | Pearson r | Paired days |",
                  "|---|---|---:|---:|---:|"])
    for site in sorted({row["site_number"] for row in rows}):
        for source in SOURCES:
            candidates = [row for row in lag_rows if row["site_number"] == site
                          and row["source"] == source and row["pearson_next_day_flow_change"] != ""]
            if not candidates:
                continue
            best = max(candidates, key=lambda row: abs(row["pearson_next_day_flow_change"]))
            lines.append(f"| {SITE_NAMES.get(site, site)} | {source} | {best['rain_lag_days']} | "
                         f"{best['pearson_next_day_flow_change']:.3f} | {best['n_pairs']:,} |")
    lines.extend(["", "## Outputs", "",
                  "- `combined_features.csv`: one row per usable next-day target, with the",
                  "  baseline and headwater features, still containing missing values.",
                  "- `split_summary.csv` and `feature_summary.csv`: flow and data quality by gage",
                  "  and chronological split.",
                  "- `monthly_summary.csv`, `rainfall_lag_correlations.csv`, and",
                  "  `rainfall_source_correlations.csv`: descriptive training-period relationships",
                  "  unless another analysis split was requested.",
                  "- PNG files: flow series/distributions, monthly flow and rain, missingness,",
                  "  rainfall lag correlations, and rainfall-source correlations.", ""])
    (output / "EDA_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).parent / "data")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--start", default="2005-01-01")
    parser.add_argument("--end", default="2025-12-31")
    parser.add_argument("--train-end", default="2019-09-22")
    parser.add_argument("--val-end", default="2022-11-11")
    parser.add_argument("--analysis-split", choices=(*SPLITS, "all"), default="train")
    parser.add_argument("--max-rain-lag", type=int, default=14)
    args = parser.parse_args()
    start, end = date.fromisoformat(args.start), date.fromisoformat(args.end)
    if start > end or args.max_rain_lag < 0:
        parser.error("Check dates and --max-rain-lag (must be nonnegative)")
    raw_dir = args.data_dir / "raw"
    rain, stations = load_rain(args.data_dir, start, end, False)
    rows = combined_rows(raw_dir, rain, start, end, args.train_end, args.val_end)
    analysis_rows = rows if args.analysis_split == "all" else [
        row for row in rows if row["split"] == args.analysis_split]
    if not analysis_rows:
        parser.error("The requested analysis split has no rows")
    local_rain = defaultdict(dict)
    for row in read_csv(raw_dir / "noaa_daily.csv"):
        value = number(row.get("prcp_mm"))
        if value is not None:
            local_rain[row["site_number"]][date.fromisoformat(row["date"])] = value
    output = args.output_dir or args.data_dir / "eda_combined"
    output.mkdir(parents=True, exist_ok=True)
    columns = ["site_number", "feature_date", "target_date", "split", "target_flow_cfs"] + FEATURE_COLUMNS
    save_csv(output / "combined_features.csv", columns, rows)
    save_csv(output / "stations.csv", list(stations[0]), stations)
    split_summary, feature_summary, monthly_summary, lag_rows, corr_rows = make_tables(
        rows, analysis_rows, local_rain, rain, args.max_rain_lag)
    for name, table in (("split_summary.csv", split_summary),
                        ("feature_summary.csv", feature_summary),
                        ("monthly_summary.csv", monthly_summary),
                        ("rainfall_lag_correlations.csv", lag_rows),
                        ("rainfall_source_correlations.csv", corr_rows)):
        save_csv(output / name, list(table[0]), table)
    plots(output, rows, feature_summary, monthly_summary, lag_rows, corr_rows)
    report(output, rows, stations, split_summary, lag_rows, args.analysis_split)
    (output / "run_config.json").write_text(json.dumps({
        "start": args.start, "end": args.end, "train_end": args.train_end,
        "val_end": args.val_end, "analysis_split": args.analysis_split,
        "max_rain_lag": args.max_rain_lag, "n_combined_rows": len(rows)}, indent=2))
    print(f"Wrote {len(rows)} combined rows and EDA artifacts to {output}")


if __name__ == "__main__":
    main()

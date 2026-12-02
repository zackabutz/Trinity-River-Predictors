#!/usr/bin/env python3
"""Test whether barometric pressure improves next-day flow forecasts.

Uses the same target rows, chronological splits and models as the headwater
comparison. Only pressure dated on or before the feature date enters a forecast.
Each gage is paired with one nearby airport station that reports GHCN-Daily ASLP.
Rows with missing pressure are kept (the imputer fills them), so every scenario
is scored on identical dates.
"""

from __future__ import annotations

import argparse
import gzip
import json
import statistics
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from compare_headwater_weather import model_for
from retrieve_data import GHCN, cached, ghcn_stations, station_weather
from train_models import (FEATURES, assign_splits, load_model_examples,
                          number, save_csv, scores)

PRESSURE_STATIONS = {"08062500": "USW00013960",   # Dallas Love Field -> Rosser
                     "08062700": "USW00013972",   # Tyler Pounds Field -> Trinidad
                     "08066250": "USW00093987"}   # Lufkin Angelina Co AP -> Goodrich
SITE_NAMES = {"08062500": "Rosser", "08062700": "Trinidad", "08066250": "Goodrich"}
PRESSURE_COLUMNS = ["pressure_hpa", "pressure_change_1d_hpa", "pressure_change_3d_hpa"]
SCENARIOS = {"baseline": (), "plus_pressure": (0, 1, 2), "plus_pressure_change": (1, 2)}


def load_pressure(data_dir: Path, start: date, end: date, refresh: bool):
    raw_dir = data_dir / "raw" / "noaa"
    stations = {s["station_id"]: s for s in ghcn_stations(cached(
        raw_dir / "ghcnd-stations.txt", f"{GHCN}/ghcnd-stations.txt", refresh))}
    series, coverage = {}, []
    days = (end - start).days + 1
    for site, sid in PRESSURE_STATIONS.items():
        raw = gzip.decompress(cached(raw_dir / f"{sid}.csv.gz",
                                     f"{GHCN}/by_station/{sid}.csv.gz", refresh))
        # Start 3 days early so 3-day changes exist on the first feature date.
        weather = station_weather(raw, start - timedelta(days=3), end)
        values = {date.fromisoformat(r["date"]): r["pressure_hpa"]
                  for r in weather if "pressure_hpa" in r}
        if not values:
            raise ValueError(f"{sid} has no quality-accepted pressure values")
        median = statistics.median(values.values())
        if not 900 <= median <= 1100:
            raise ValueError(f"{sid} median pressure {median:.1f} is not a plausible hPa value; "
                             "check the ASLP unit conversion in retrieve_data.ELEMENTS")
        in_period = sum(1 for d in values if start <= d <= end)
        series[site] = values
        coverage.append({"site_number": site, "site_name": SITE_NAMES[site],
                         "station_id": sid, "station_name": stations[sid]["station_name"],
                         "pressure_days": in_period, "period_days": days,
                         "pressure_coverage": round(in_period / days, 4),
                         "median_hpa": round(median, 1),
                         "first_date": min(values).isoformat(), "last_date": max(values).isoformat()})
    return series, coverage


def pressure_features(values: dict, day: date):
    p0, p1, p3 = (values.get(day - timedelta(days=n)) for n in (0, 1, 3))
    return [p0,
            p0 - p1 if p0 is not None and p1 is not None else None,
            p0 - p3 if p0 is not None and p3 is not None else None]


def compare(rows, pressure, models, scenarios, output_dir: Path):
    predictions, metrics = [], []
    for site in sorted({r["site_number"] for r in rows}):
        site_rows = [r for r in rows if r["site_number"] == site]
        y = np.asarray([r["target_flow_cfs"] for r in site_rows], dtype=float)
        base = np.asarray([[number(r.get(f)) if number(r.get(f)) is not None else np.nan
                            for f in FEATURES] for r in site_rows], dtype=float)
        extra = np.asarray([[np.nan if x is None else x for x in pressure_features(
            pressure[site], date.fromisoformat(r["feature_date"]))] for r in site_rows], dtype=float)
        idx = {s: np.asarray([i for i, r in enumerate(site_rows) if r["split"] == s])
               for s in ("train", "validation", "test")}
        if any(not len(v) for v in idx.values()):
            raise ValueError(f"A split has no rows at {site}")
        threshold = float(np.quantile(y[idx["train"]], 0.90))
        for scenario, cols in scenarios.items():
            matrix = np.column_stack([base] + [extra[:, c] for c in cols])
            matrix = matrix[:, np.isfinite(matrix[idx["train"]]).any(axis=0)]
            for name in models:
                fitted = None if name == "persistence" else model_for(name).fit(
                    matrix[idx["train"]], y[idx["train"]])
                for split in ("validation", "test"):
                    i = idx[split]
                    estimate = (np.asarray([site_rows[k]["flow_today_cfs"] for k in i], dtype=float)
                                if fitted is None else np.maximum(0, fitted.predict(matrix[i])))
                    for k, p in zip(i, estimate):
                        predictions.append({"site_number": site, "scenario": scenario, "model": name,
                                            "split": split, "feature_date": site_rows[k]["feature_date"],
                                            "target_date": site_rows[k]["target_date"],
                                            "actual_cfs": y[k], "predicted_cfs": float(p),
                                            "high_flow": int(y[k] >= threshold)})
                print(f"{SITE_NAMES[site]} {name} {scenario}: fitted", flush=True)

    def score_group(group):
        high = [r for r in group if r["high_flow"]]
        return {**scores([r["actual_cfs"] for r in group], [r["predicted_cfs"] for r in group]),
                "high_flow_n": len(high),
                "high_flow_mae_cfs": float(np.mean([abs(r["actual_cfs"] - r["predicted_cfs"])
                                                    for r in high])) if high else ""}

    for site in [*PRESSURE_STATIONS, "overall"]:
        for scenario in scenarios:
            for name in models:
                for split in ("validation", "test"):
                    group = [r for r in predictions if r["scenario"] == scenario and r["model"] == name
                             and r["split"] == split and (site == "overall" or r["site_number"] == site)]
                    if group:
                        metrics.append({"site_number": site, "scenario": scenario, "model": name,
                                        "split": split, **score_group(group)})
    ref = {(m["site_number"], m["model"], m["split"]): m for m in metrics if m["scenario"] == "baseline"}
    for m in metrics:
        b = ref[(m["site_number"], m["model"], m["split"])]
        m["mae_change_vs_baseline_cfs"] = m["mae_cfs"] - b["mae_cfs"]
        m["rmse_change_vs_baseline_cfs"] = m["rmse_cfs"] - b["rmse_cfs"]
        m["high_flow_mae_change_cfs"] = (m["high_flow_mae_cfs"] - b["high_flow_mae_cfs"]
                                         if m["high_flow_mae_cfs"] != "" and b["high_flow_mae_cfs"] != "" else "")
    output_dir.mkdir(parents=True, exist_ok=True)
    save_csv(output_dir / "metrics.csv", list(metrics[0]), metrics)
    save_csv(output_dir / "predictions.csv", list(predictions[0]), predictions)
    return metrics


def print_summary(metrics, models, scenarios):
    print("\nTest MAE in cfs (negative change = pressure helped)")
    for site in [*PRESSURE_STATIONS, "overall"]:
        print(f"\n{SITE_NAMES.get(site, 'Overall')}")
        for name in models:
            line = [f"  {name:18s}"]
            for scenario in scenarios:
                m = next(x for x in metrics if x["site_number"] == site and x["model"] == name
                         and x["scenario"] == scenario and x["split"] == "test")
                change = "" if scenario == "baseline" else f" ({m['mae_change_vs_baseline_cfs']:+.0f})"
                line.append(f"{scenario}: {m['mae_cfs']:.0f}{change}")
            print("  ".join(line))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path(__file__).parent / "data")
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--start", default="2005-01-01")
    p.add_argument("--end", default="2024-12-31",
                   help="GHCN inventory shows pressure records ending in 2024")
    p.add_argument("--train-end", default="2019-09-22")
    p.add_argument("--val-end", default="2022-11-11")
    p.add_argument("--models", nargs="+", default=("linear_regression", "gradient_boosting", "random_forest"),
                   choices=("persistence", "linear_regression", "gradient_boosting", "random_forest", "svr"))
    p.add_argument("--scenarios", nargs="+", default=tuple(SCENARIOS), choices=tuple(SCENARIOS))
    p.add_argument("--refresh", action="store_true")
    args = p.parse_args()
    start, end = date.fromisoformat(args.start), date.fromisoformat(args.end)
    if start > end or "baseline" not in args.scenarios:
        p.error("--start must precede --end, and --scenarios must include baseline")
    rows, source = load_model_examples(args.data_dir)
    rows = [r for r in rows if start <= date.fromisoformat(r["feature_date"]) <= end]
    if not rows:
        p.error("No examples; run retrieve_data.py first")
    assign_splits(rows, args.train_end, args.val_end)
    pressure, coverage = load_pressure(args.data_dir, start, end, args.refresh)
    output = args.output_dir or args.data_dir / "pressure_comparison"
    output.mkdir(parents=True, exist_ok=True)
    save_csv(output / "stations.csv", list(coverage[0]), coverage)
    for c in coverage:
        print(f"{c['site_name']}: {c['station_name']} ({c['station_id']}) "
              f"{100 * c['pressure_coverage']:.1f}% coverage, median {c['median_hpa']} hPa")
    scenarios = {k: SCENARIOS[k] for k in args.scenarios}
    metrics = compare(rows, pressure, args.models, scenarios, output)
    (output / "run_config.json").write_text(json.dumps({
        "start": args.start, "end": args.end, "train_end": args.train_end, "val_end": args.val_end,
        "models": args.models, "scenarios": args.scenarios, "stations": PRESSURE_STATIONS,
        "data_source": str(source or args.data_dir / "raw")}, indent=2))
    print_summary(metrics, args.models, scenarios)
    print(f"\nWrote {len(metrics)} score rows to {output}")


if __name__ == "__main__":
    main()
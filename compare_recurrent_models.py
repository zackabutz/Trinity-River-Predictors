#!/usr/bin/env python3
"""Compare LSTM, GRU, and classical next-day flow models on matched dates."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import defaultdict
from datetime import date
from pathlib import Path

os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")

import joblib
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from compare_headwater_weather import FORKS, load_headwater_context, rain_features
from train_models import FEATURES, assign_splits, load_model_examples, number, save_csv, scores

SCENARIOS = ("baseline", "plus_all")
CLASSICAL = ("persistence", "linear_regression", "gradient_boosting", "random_forest", "svr")
RECURRENT = ("lstm", "gru")
RAIN_COLUMNS = tuple(f"{fork}_{suffix}" for fork in FORKS
                     for suffix in ("prcp_mm", "prcp_lag_1d_mm", "prcp_sum_3d_mm", "prcp_sum_7d_mm"))


def endpoint_indices(rows: list[dict], days: int) -> dict[str, np.ndarray]:
    """Select targets with a complete, consecutive feature-date history."""
    dates = [date.fromisoformat(row["feature_date"]) for row in rows]
    selected = defaultdict(list)
    for end in range(days - 1, len(rows)):
        window = dates[end - days + 1:end + 1]
        if (window[-1] - window[0]).days == days - 1 and all(
                (right - left).days == 1 for left, right in zip(window, window[1:])):
            selected[rows[end]["split"]].append(end)
    if any(not selected[split] for split in ("train", "validation", "test")):
        raise ValueError("At least one split has no complete sequence endpoints")
    return {split: np.asarray(selected[split], dtype=int)
            for split in ("train", "validation", "test")}


def classical_model(name: str, seed: int) -> Pipeline:
    steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if name in ("linear_regression", "svr"):
        steps.append(("scale", StandardScaler()))
    regressors = {
        "linear_regression": lambda: LinearRegression(),
        "gradient_boosting": lambda: GradientBoostingRegressor(random_state=seed),
        "random_forest": lambda: RandomForestRegressor(
            n_estimators=200, min_samples_leaf=3, random_state=seed, n_jobs=-1),
        "svr": lambda: SVR(C=10, epsilon=0.1),
    }
    steps.append(("model", regressors[name]()))
    return Pipeline(steps)


def make_network(tf, kind: str, days: int, width: int, units: int = 32):
    cell = tf.keras.layers.LSTM if kind == "lstm" else tf.keras.layers.GRU
    network = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(days, width)),
        cell(units), tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(1),
    ])
    network.compile(optimizer="adam", loss="mse")
    return network


def weight_hash(weights) -> str:
    digest = hashlib.sha256()
    for weight in weights:
        digest.update(np.asarray(weight).tobytes())
    return digest.hexdigest()


def matrices(rows, rain):
    base = np.asarray([[number(row.get(col)) if number(row.get(col)) is not None else np.nan
                        for col in FEATURES] for row in rows], dtype=float)
    days = [date.fromisoformat(row["feature_date"]) for row in rows]
    if rain is None:
        extra = np.asarray([[number(row.get(column)) for column in RAIN_COLUMNS]
                            for row in rows], dtype=float)
    else:
        extra = np.asarray([[value if value is not None else np.nan
                             for fork in FORKS for value in rain_features(rain[fork], day)]
                            for day in days], dtype=float)
    return base, extra


def prepare_recurrent(base, extra, train_idx):
    """Fit preprocessing on training endpoints; preserve common pair width."""
    keep_base = np.isfinite(base[train_idx]).any(axis=0)
    keep_extra = np.isfinite(extra[train_idx]).any(axis=0)
    base = base[:, keep_base]
    extra = extra[:, keep_extra]
    base_imputer = SimpleImputer(strategy="median", add_indicator=True).fit(base[train_idx])
    base_scaler = StandardScaler().fit(base_imputer.transform(base[train_idx]))
    base_scaled = base_scaler.transform(base_imputer.transform(base)).astype("float32")
    extra_imputer = SimpleImputer(strategy="median", add_indicator=True).fit(extra[train_idx])
    extra_scaler = StandardScaler().fit(extra_imputer.transform(extra[train_idx]))
    extra_scaled = extra_scaler.transform(extra_imputer.transform(extra)).astype("float32")
    zero_extra = np.zeros_like(extra_scaled)
    arrays = {"baseline": np.column_stack((base_scaled, zero_extra)),
              "plus_all": np.column_stack((base_scaled, extra_scaled))}
    preprocessing = {"base_features": [name for name, keep in zip(FEATURES, keep_base) if keep],
                     "headwater_features": [name for name, keep in zip(RAIN_COLUMNS, keep_extra) if keep],
                     "base_imputer": base_imputer, "base_scaler": base_scaler,
                     "headwater_imputer": extra_imputer, "headwater_scaler": extra_scaler}
    return arrays, preprocessing


def sequence_array(matrix, indices, days):
    return np.asarray([matrix[end - days + 1:end + 1] for end in indices], dtype="float32")


def add_predictions(output, site, rows, y, idx, estimated, scenario, model, high_threshold):
    if len(idx) != len(estimated):
        raise AssertionError("Prediction and target counts differ")
    for i, value in zip(idx, estimated):
        row = rows[int(i)]
        output.append({"site_number": site, "scenario": scenario, "model": model,
                       "split": row["split"], "feature_date": row["feature_date"],
                       "target_date": row["target_date"], "actual_cfs": float(y[i]),
                       "predicted_cfs": float(max(0, value)),
                       "high_flow": int(y[i] >= high_threshold)})


def fit_site(tf, site, rows, rain, days, epochs, seed, batch_size, output_dir):
    y = np.asarray([row["target_flow_cfs"] for row in rows], dtype=float)
    indices = endpoint_indices(rows, days)
    threshold = float(np.quantile(y[indices["train"]], 0.90))
    base, extra = matrices(rows, rain)
    predictions = []
    for scenario in SCENARIOS:
        full = base if scenario == "baseline" else np.column_stack((base, extra))
        keep = np.isfinite(full[indices["train"]]).any(axis=0)
        matrix = full[:, keep]
        for model in CLASSICAL:
            if model == "persistence":
                for split in ("validation", "test"):
                    idx = indices[split]
                    add_predictions(predictions, site, rows, y, idx,
                                    [rows[int(i)]["flow_today_cfs"] for i in idx],
                                    scenario, model, threshold)
                continue
            estimator = classical_model(model, seed)
            estimator.fit(matrix[indices["train"]], y[indices["train"]])
            for split in ("validation", "test"):
                idx = indices[split]
                add_predictions(predictions, site, rows, y, idx,
                                estimator.predict(matrix[idx]), scenario, model, threshold)
            print(f"{site} {model} {scenario}: fitted", flush=True)

    arrays, preprocessing = prepare_recurrent(base, extra, indices["train"])
    target_scaler = StandardScaler().fit(y[indices["train"]].reshape(-1, 1))
    preprocessing["target_scaler"] = target_scaler
    preprocessing["sequence_days"] = days
    preprocessing["headwater_station_ids"] = {fork: spec["station_id"] for fork, spec in FORKS.items()}
    site_dir = output_dir / "fitted" / site
    site_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessing, site_dir / "recurrent_preprocessing.joblib")
    initial_hashes = {}
    for kind in RECURRENT:
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(seed)
        template = make_network(tf, kind, days, arrays["baseline"].shape[1])
        initial_weights = [weight.copy() for weight in template.get_weights()]
        initial_hash = weight_hash(initial_weights)
        del template
        initial_hashes[kind] = {}
        for scenario in SCENARIOS:
            tf.keras.backend.clear_session()
            tf.keras.utils.set_random_seed(seed)
            network = make_network(tf, kind, days, arrays[scenario].shape[1])
            network.set_weights(initial_weights)
            observed_hash = weight_hash(network.get_weights())
            if observed_hash != initial_hash:
                raise AssertionError(f"Starting weights differ for {kind} {scenario}")
            initial_hashes[kind][scenario] = observed_hash
            x_train = sequence_array(arrays[scenario], indices["train"], days)
            x_val = sequence_array(arrays[scenario], indices["validation"], days)
            y_train = target_scaler.transform(y[indices["train"]].reshape(-1, 1))
            y_val = target_scaler.transform(y[indices["validation"]].reshape(-1, 1))
            network.fit(x_train, y_train, validation_data=(x_val, y_val),
                        epochs=epochs, batch_size=batch_size, shuffle=False, verbose=0,
                        callbacks=[tf.keras.callbacks.EarlyStopping(
                            monitor="val_loss", patience=5, restore_best_weights=True)])
            network.save(site_dir / f"{kind}_{scenario}.keras")
            for split, x in (("validation", x_val),
                             ("test", sequence_array(arrays[scenario], indices["test"], days))):
                estimate = target_scaler.inverse_transform(network.predict(
                    x, batch_size=batch_size, verbose=0)).ravel()
                add_predictions(predictions, site, rows, y, indices[split],
                                estimate, scenario, kind, threshold)
            print(f"{site} {kind} {scenario}: fitted", flush=True)
            del network
    return predictions, threshold, initial_hashes, {split: len(idx) for split, idx in indices.items()}


def aggregate_metrics(predictions):
    groups = defaultdict(list)
    for row in predictions:
        for site in (row["site_number"], "overall"):
            groups[(site, row["scenario"], row["model"], row["split"])].append(row)
    metrics = []
    for (site, scenario, model, split), group in sorted(groups.items()):
        actual = [row["actual_cfs"] for row in group]
        predicted = [row["predicted_cfs"] for row in group]
        high = [row for row in group if row["high_flow"]]
        metrics.append({"site_number": site, "scenario": scenario, "model": model,
                        "split": split, **scores(actual, predicted),
                        "high_flow_n": len(high),
                        "high_flow_mae_cfs": float(np.mean([
                            abs(row["actual_cfs"] - row["predicted_cfs"]) for row in high])) if high else ""})
    baseline = {(row["site_number"], row["model"], row["split"]): row
                for row in metrics if row["scenario"] == "baseline"}
    for row in metrics:
        reference = baseline[(row["site_number"], row["model"], row["split"])]
        row["mae_change_vs_baseline_cfs"] = row["mae_cfs"] - reference["mae_cfs"]
        row["rmse_change_vs_baseline_cfs"] = row["rmse_cfs"] - reference["rmse_cfs"]
        row["high_flow_mae_change_vs_baseline_cfs"] = (
            row["high_flow_mae_cfs"] - reference["high_flow_mae_cfs"]
            if row["high_flow_mae_cfs"] != "" and reference["high_flow_mae_cfs"] != "" else "")
    for site in sorted({row["site_number"] for row in metrics}):
        for split in ("validation", "test"):
            ranked = sorted((row for row in metrics if row["site_number"] == site and row["split"] == split),
                            key=lambda row: row["mae_cfs"])
            for rank, row in enumerate(ranked, 1):
                row["mae_rank"] = rank
    return metrics


def validate_predictions(predictions, counts):
    groups = defaultdict(list)
    for row in predictions:
        if date.fromisoformat(row["feature_date"]) >= date.fromisoformat(row["target_date"]):
            raise AssertionError("A feature date is not before its target date")
        groups[(row["site_number"], row["scenario"], row["model"], row["split"])].append(row)
    for site, by_split in counts.items():
        for split in ("validation", "test"):
            expected_dates = None
            for scenario in SCENARIOS:
                for model in CLASSICAL + RECURRENT:
                    group = groups[(site, scenario, model, split)]
                    if len(group) != by_split[split]:
                        raise AssertionError(f"Mismatched prediction count: {site} {scenario} {model} {split}")
                    dates = {row["target_date"] for row in group}
                    if len(dates) != len(group):
                        raise AssertionError("Duplicate target date")
                    if expected_dates is None:
                        expected_dates = dates
                    elif dates != expected_dates:
                        raise AssertionError(f"Mismatched target dates at {site} {split}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).parent / "data")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--start", default="2005-01-01")
    parser.add_argument("--end", default="2025-12-31")
    parser.add_argument("--train-end", default="2019-09-22")
    parser.add_argument("--val-end", default="2022-11-11")
    parser.add_argument("--sequence-days", type=int, default=14)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.sequence_days < 2 or args.epochs < 1 or args.batch_size < 1:
        parser.error("Sequence days must be at least 2; epochs and batch size must be positive")
    start, end = date.fromisoformat(args.start), date.fromisoformat(args.end)
    if start > end:
        parser.error("--start must be on or before --end")
    source_rows, source = load_model_examples(args.data_dir, require_headwater=True)
    rows = [row for row in source_rows
            if start <= date.fromisoformat(row["feature_date"]) <= end]
    if not rows:
        parser.error("No examples found; run retrieve_data.py first")
    assign_splits(rows, args.train_end, args.val_end)
    rain, stations = load_headwater_context(args.data_dir, source, start, end)
    print(f"Using model rows from {source or args.data_dir / 'raw'}", flush=True)
    import tensorflow as tf
    tf.config.set_visible_devices([], "GPU")
    tf.config.experimental.enable_op_determinism()
    output_dir = args.output_dir or args.data_dir / "recurrent_comparison"
    output_dir.mkdir(parents=True, exist_ok=True)
    save_csv(output_dir / "stations.csv", list(stations[0]), stations)
    predictions = []
    thresholds, hashes, counts = {}, {}, {}
    for site in sorted({row["site_number"] for row in rows}):
        site_rows = [row for row in rows if row["site_number"] == site]
        site_predictions, threshold, site_hashes, site_counts = fit_site(
            tf, site, site_rows, rain, args.sequence_days, args.epochs,
            args.seed, args.batch_size, output_dir)
        predictions.extend(site_predictions)
        thresholds[site], hashes[site], counts[site] = threshold, site_hashes, site_counts
    validate_predictions(predictions, counts)
    predictions.sort(key=lambda row: (row["target_date"], row["site_number"], row["scenario"], row["model"]))
    metrics = aggregate_metrics(predictions)
    save_csv(output_dir / "predictions.csv", list(predictions[0]), predictions)
    save_csv(output_dir / "metrics.csv", list(metrics[0]), metrics)
    config = {"start": args.start, "end": args.end, "train_end": args.train_end,
              "val_end": args.val_end, "sequence_days": args.sequence_days,
              "data_source": str(source or args.data_dir / "raw"),
              "epochs": args.epochs, "batch_size": args.batch_size, "seed": args.seed,
              "models": list(CLASSICAL + RECURRENT), "scenarios": list(SCENARIOS),
              "high_flow_training_p90_cfs": thresholds,
              "initial_weight_sha256": hashes, "endpoint_counts": counts,
              "tensorflow_version": tf.__version__}
    (output_dir / "run_config.json").write_text(json.dumps(config, indent=2))
    print(f"Wrote {len(metrics)} metric rows and {len(predictions)} predictions to {output_dir}")


if __name__ == "__main__":
    main()

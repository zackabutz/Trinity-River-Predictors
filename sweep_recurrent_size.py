#!/usr/bin/env python3
"""Sweep paired LSTM/GRU widths; select on validation before testing."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import time
from collections import defaultdict
from datetime import date
from pathlib import Path

os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")

import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler

from compare_headwater_weather import FORKS, load_headwater_context
from compare_recurrent_models import (SCENARIOS, endpoint_indices, make_network,
                                      matrices, prepare_recurrent, sequence_array,
                                      weight_hash)
from train_models import assign_splits, load_model_examples, save_csv, scores

TRIAL_COLUMNS = ["site_number", "architecture", "units", "seed", "scenario",
                 "train_n", "validation_n", "parameter_count", "epochs_run",
                 "best_epoch", "training_seconds", "initial_weight_sha256",
                 "validation_mae_cfs", "validation_rmse_cfs", "validation_r2",
                 "validation_high_flow_n", "validation_high_flow_mae_cfs",
                 "model_path", "history_path"]
PREDICTION_COLUMNS = ["site_number", "architecture", "units", "seed", "scenario",
                      "feature_date", "target_date", "actual_cfs", "predicted_cfs",
                      "high_flow"]
PERSISTENCE_COLUMNS = ["site_number", "split", "feature_date", "target_date",
                       "actual_cfs", "predicted_cfs", "high_flow"]


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prediction_rows(site, architecture, units, seed, scenario, rows, indices,
                    actual, estimated, threshold):
    if len(indices) != len(estimated):
        raise AssertionError("Prediction and endpoint counts differ")
    result = []
    for index, value in zip(indices, estimated):
        row = rows[int(index)]
        if date.fromisoformat(row["feature_date"]) >= date.fromisoformat(row["target_date"]):
            raise AssertionError("Feature date is not before target date")
        result.append({"site_number": site, "architecture": architecture,
                       "units": units, "seed": seed, "scenario": scenario,
                       "feature_date": row["feature_date"], "target_date": row["target_date"],
                       "actual_cfs": float(actual[index]),
                       "predicted_cfs": float(max(0, value)),
                       "high_flow": int(actual[index] >= threshold)})
    return result


def evaluate(rows):
    values = scores([row["actual_cfs"] for row in rows],
                    [row["predicted_cfs"] for row in rows])
    high = [row for row in rows if row["high_flow"]]
    values["high_flow_n"] = len(high)
    values["high_flow_mae_cfs"] = (float(statistics.mean(
        abs(row["actual_cfs"] - row["predicted_cfs"]) for row in high))
        if high else "")
    return values


def persistence_rows(site, rows, indices, split, threshold):
    result = []
    for index in indices:
        row = rows[int(index)]
        if row["split"] != split or date.fromisoformat(row["feature_date"]) >= date.fromisoformat(row["target_date"]):
            raise AssertionError("Persistence endpoint has an invalid split or date")
        result.append({"site_number": site, "split": split,
                       "feature_date": row["feature_date"], "target_date": row["target_date"],
                       "actual_cfs": float(row["target_flow_cfs"]),
                       "predicted_cfs": float(row["flow_today_cfs"]),
                       "high_flow": int(row["target_flow_cfs"] >= threshold)})
    return result


def summarize_trials(trials, units, seeds, sites, architectures):
    summary = []
    for site in sites:
        for architecture in architectures:
            for scenario in SCENARIOS:
                for width in units:
                    group = [row for row in trials if row["site_number"] == site
                             and row["architecture"] == architecture
                             and row["scenario"] == scenario and row["units"] == width]
                    if {row["seed"] for row in group} != set(seeds):
                        raise AssertionError(f"Incomplete seed set for {site} {architecture} {scenario} {width}")
                    maes = [row["validation_mae_cfs"] for row in group]
                    high = [row["validation_high_flow_mae_cfs"] for row in group
                            if row["validation_high_flow_mae_cfs"] != ""]
                    summary.append({"site_number": site, "architecture": architecture,
                                    "scenario": scenario, "units": width, "seed_count": len(group),
                                    "mean_validation_mae_cfs": statistics.mean(maes),
                                    "sd_validation_mae_cfs": statistics.stdev(maes) if len(maes) > 1 else 0.0,
                                    "mean_validation_high_flow_mae_cfs": statistics.mean(high) if high else "",
                                    "mean_training_seconds": statistics.mean(
                                        row["training_seconds"] for row in group)})
    selected = []
    for site in sites:
        for architecture in architectures:
            for scenario in SCENARIOS:
                candidates = [row for row in summary if row["site_number"] == site
                              and row["architecture"] == architecture and row["scenario"] == scenario]
                selected.append(min(candidates, key=lambda row: (
                    row["mean_validation_mae_cfs"], row["units"])).copy())
    return summary, selected


def check_trial_dates(predictions, expected, sites, architectures, units, seeds):
    groups = defaultdict(set)
    for row in predictions:
        key = (row["site_number"], row["architecture"], row["units"],
               row["seed"], row["scenario"])
        groups[key].add(row["target_date"])
    for site in sites:
        for architecture in architectures:
            for width in units:
                for seed in seeds:
                    for scenario in SCENARIOS:
                        key = (site, architecture, width, seed, scenario)
                        if groups[key] != expected[site]:
                            raise AssertionError(f"Mismatched validation dates: {key}")


def selected_test_summary(metrics, sites, architectures, seeds, predictions):
    result = []
    for site in list(sites) + ["overall"]:
        for architecture in architectures:
            for scenario in SCENARIOS:
                group = []
                for seed in seeds:
                    if site == "overall":
                        subset = [row for row in predictions if row["architecture"] == architecture
                                  and row["scenario"] == scenario and row["seed"] == seed]
                        group.append(evaluate(subset))
                    else:
                        group.append(next(row for row in metrics if row["site_number"] == site
                                          and row["architecture"] == architecture
                                          and row["scenario"] == scenario and row["seed"] == seed))
                maes = [row["mae_cfs"] for row in group]
                high = [row["high_flow_mae_cfs"] for row in group if row["high_flow_mae_cfs"] != ""]
                result.append({"site_number": site, "architecture": architecture,
                               "scenario": scenario, "seed_count": len(group),
                               "mean_test_mae_cfs": statistics.mean(maes),
                               "sd_test_mae_cfs": statistics.stdev(maes) if len(maes) > 1 else 0.0,
                               "mean_test_rmse_cfs": statistics.mean(row["rmse_cfs"] for row in group),
                               "mean_test_high_flow_mae_cfs": statistics.mean(high) if high else ""})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).parent / "data")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--sites", nargs="+", choices=("08062500", "08062700", "08066250"),
                        default=("08062500", "08062700", "08066250"))
    parser.add_argument("--architectures", nargs="+", choices=("lstm", "gru"),
                        default=("lstm", "gru"))
    parser.add_argument("--units", nargs="+", type=int, default=(16, 32, 64))
    parser.add_argument("--seeds", nargs="+", type=int, default=(42, 43, 44))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--require-gpu", action="store_true",
                        help="Fail before writing outputs if TensorFlow cannot see a GPU")
    args = parser.parse_args()
    if args.epochs < 1 or any(width < 1 for width in args.units):
        parser.error("--epochs and all --units must be positive")
    if len(set(args.units)) != len(args.units) or len(set(args.seeds)) != len(args.seeds):
        parser.error("--units and --seeds must not contain duplicates")
    sites, architectures, units, seeds = (tuple(args.sites), tuple(args.architectures),
                                         tuple(args.units), tuple(args.seeds))
    if len(set(sites)) != len(sites) or len(set(architectures)) != len(architectures):
        parser.error("--sites and --architectures must not contain duplicates")

    import tensorflow as tf
    gpus = tf.config.list_physical_devices("GPU")
    if args.require_gpu and not gpus:
        parser.error("No TensorFlow GPU detected. Check WSL2, NVIDIA driver, and GPU dependencies")
    tf.config.experimental.enable_op_determinism()
    print(f"TensorFlow {tf.__version__}; devices: {[device.name for device in gpus] or ['CPU']}", flush=True)

    output = args.output_dir or args.data_dir / "size_sweep"
    if output.exists() and any(output.iterdir()):
        parser.error(f"Output directory is not empty: {output}. Choose a new --output-dir")
    rows, source = load_model_examples(args.data_dir, require_headwater=True)
    if not rows:
        parser.error("No forecast examples found; run retrieve_data.py or copy data/raw first")
    assign_splits(rows, "2019-09-22", "2022-11-11")
    rain, station_rows = load_headwater_context(
        args.data_dir, source, date(2005, 1, 1), date(2025, 12, 31))
    print(f"Using model rows from {source or args.data_dir / 'raw'}", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    save_csv(output / "stations.csv", list(station_rows[0]), station_rows)
    if source is None:
        input_paths = [args.data_dir / "raw" / name for name in
                       ("usgs_sites.csv", "usgs_daily.csv", "noaa_daily.csv")]
        input_paths += [args.data_dir / "raw" / "noaa" / f"{spec['station_id']}.csv.gz"
                        for spec in FORKS.values()]
    else:
        input_paths = [source, source.parent / "stations.csv"]
    config = {"data_period": [min(row["feature_date"] for row in rows),
                              max(row["feature_date"] for row in rows)],
              "train_end": "2019-09-22", "validation_end": "2022-11-11",
              "sequence_days": 14, "batch_size": 64, "max_epochs": args.epochs,
              "sites": sites, "architectures": architectures, "units": units,
              "seeds": seeds, "scenarios": SCENARIOS,
              "tensorflow_version": tf.__version__,
              "gpu_devices": [device.name for device in gpus],
              "data_source": str(source or args.data_dir / "raw"),
              "input_sha256": {str(path.relative_to(args.data_dir)): file_hash(path)
                               for path in input_paths}}
    (output / "run_config.json").write_text(json.dumps(config, indent=2))

    trials, validation_predictions, persistence_validation = [], [], []
    expected_dates, counts, thresholds = {}, {}, {}
    for site in sites:
        site_rows = [row for row in rows if row["site_number"] == site]
        y = np.asarray([row["target_flow_cfs"] for row in site_rows], dtype=float)
        idx = endpoint_indices(site_rows, 14)
        counts[site] = {split: len(values) for split, values in idx.items()}
        expected_dates[site] = {site_rows[int(i)]["target_date"] for i in idx["validation"]}
        threshold = float(np.quantile(y[idx["train"]], 0.90))
        thresholds[site] = threshold
        persistence_validation.extend(persistence_rows(
            site, site_rows, idx["validation"], "validation", threshold))
        base, extra = matrices(site_rows, rain)
        arrays, preprocessing = prepare_recurrent(base, extra, idx["train"])
        target_scaler = StandardScaler().fit(y[idx["train"]].reshape(-1, 1))
        preprocessing["target_scaler"] = target_scaler
        preprocessing["sequence_days"] = 14
        preprocessing["headwater_station_ids"] = {fork: spec["station_id"] for fork, spec in FORKS.items()}
        site_dir = output / "fitted" / site
        site_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(preprocessing, site_dir / "preprocessing.joblib")
        x_train = {scenario: sequence_array(arrays[scenario], idx["train"], 14)
                   for scenario in SCENARIOS}
        x_val = {scenario: sequence_array(arrays[scenario], idx["validation"], 14)
                 for scenario in SCENARIOS}
        y_train = target_scaler.transform(y[idx["train"]].reshape(-1, 1))
        y_val = target_scaler.transform(y[idx["validation"]].reshape(-1, 1))
        for architecture in architectures:
            for width in units:
                for seed in seeds:
                    tf.keras.backend.clear_session()
                    tf.keras.utils.set_random_seed(seed)
                    template = make_network(tf, architecture, 14, arrays["baseline"].shape[1], width)
                    starting_weights = [weight.copy() for weight in template.get_weights()]
                    initial_hash = weight_hash(starting_weights)
                    del template
                    pair_hashes = []
                    for scenario in SCENARIOS:
                        tf.keras.backend.clear_session()
                        tf.keras.utils.set_random_seed(seed)
                        network = make_network(tf, architecture, 14, arrays[scenario].shape[1], width)
                        network.set_weights(starting_weights)
                        observed_hash = weight_hash(network.get_weights())
                        if observed_hash != initial_hash:
                            raise AssertionError("Paired initial weights differ")
                        pair_hashes.append(observed_hash)
                        started = time.perf_counter()
                        history = network.fit(
                            x_train[scenario], y_train,
                            validation_data=(x_val[scenario], y_val),
                            epochs=args.epochs, batch_size=64, shuffle=False, verbose=0,
                            callbacks=[tf.keras.callbacks.EarlyStopping(
                                monitor="val_loss", patience=5, restore_best_weights=True)])
                        seconds = time.perf_counter() - started
                        history_values = {key: [float(value) for value in values]
                                          for key, values in history.history.items()}
                        best_epoch = int(np.argmin(history_values["val_loss"])) + 1
                        model_rel = Path("fitted") / site / architecture / f"units_{width}" / f"seed_{seed}" / f"{scenario}.keras"
                        history_rel = Path("histories") / site / architecture / f"units_{width}_seed_{seed}_{scenario}.json"
                        (output / model_rel).parent.mkdir(parents=True, exist_ok=True)
                        (output / history_rel).parent.mkdir(parents=True, exist_ok=True)
                        network.save(output / model_rel)
                        (output / history_rel).write_text(json.dumps(history_values, indent=2))
                        estimate = target_scaler.inverse_transform(network.predict(
                            x_val[scenario], batch_size=64, verbose=0)).ravel()
                        predicted = prediction_rows(site, architecture, width, seed,
                                                    scenario, site_rows, idx["validation"],
                                                    y, estimate, threshold)
                        validation_predictions.extend(predicted)
                        metric = evaluate(predicted)
                        trials.append({"site_number": site, "architecture": architecture,
                                       "units": width, "seed": seed, "scenario": scenario,
                                       "train_n": len(idx["train"]), "validation_n": len(idx["validation"]),
                                       "parameter_count": network.count_params(),
                                       "epochs_run": len(history_values["val_loss"]),
                                       "best_epoch": best_epoch, "training_seconds": seconds,
                                       "initial_weight_sha256": observed_hash,
                                       "validation_mae_cfs": metric["mae_cfs"],
                                       "validation_rmse_cfs": metric["rmse_cfs"],
                                       "validation_r2": metric["r2"],
                                       "validation_high_flow_n": metric["high_flow_n"],
                                       "validation_high_flow_mae_cfs": metric["high_flow_mae_cfs"],
                                       "model_path": str(model_rel), "history_path": str(history_rel)})
                        print(f"{site} {architecture} {width} seed {seed} {scenario}: "
                              f"validation MAE {metric['mae_cfs']:.1f} cfs; {seconds:.1f}s", flush=True)
                        del network
                    if pair_hashes[0] != pair_hashes[1]:
                        raise AssertionError("Pair started from different weights")

    check_trial_dates(validation_predictions, expected_dates, sites, architectures, units, seeds)
    save_csv(output / "trials.csv", TRIAL_COLUMNS, trials)
    save_csv(output / "validation_predictions.csv", PREDICTION_COLUMNS, validation_predictions)
    save_csv(output / "persistence_validation_predictions.csv",
             PERSISTENCE_COLUMNS, persistence_validation)
    summary, selected = summarize_trials(trials, units, seeds, sites, architectures)
    save_csv(output / "validation_summary.csv", list(summary[0]), summary)
    save_csv(output / "selected_widths.csv", list(selected[0]), selected)
    config["endpoint_counts"] = counts
    config["high_flow_training_p90_cfs"] = thresholds
    config["selection_rule"] = "lowest mean validation MAE across seeds; ties choose smaller width"
    config["selection_completed_before_test"] = True
    (output / "run_config.json").write_text(json.dumps(config, indent=2))

    test_predictions, test_metrics, persistence_test = [], [], []
    all_width_test_predictions, all_width_test_metrics = [], []
    selected_lookup = {(row["site_number"], row["architecture"], row["scenario"]): row["units"]
                       for row in selected}
    for site in sites:
        site_rows = [row for row in rows if row["site_number"] == site]
        y = np.asarray([row["target_flow_cfs"] for row in site_rows], dtype=float)
        idx = endpoint_indices(site_rows, 14)
        persistence_test.extend(persistence_rows(
            site, site_rows, idx["test"], "test", thresholds[site]))
        base, extra = matrices(site_rows, rain)
        arrays, _ = prepare_recurrent(base, extra, idx["train"])
        preprocessing = joblib.load(output / "fitted" / site / "preprocessing.joblib")
        target_scaler = preprocessing["target_scaler"]
        expected_test_dates = {site_rows[int(i)]["target_date"] for i in idx["test"]}
        for architecture in architectures:
            for scenario in SCENARIOS:
                x_test = sequence_array(arrays[scenario], idx["test"], 14)
                for width in units:
                    for seed in seeds:
                        model_rel = Path("fitted") / site / architecture / f"units_{width}" / f"seed_{seed}" / f"{scenario}.keras"
                        tf.keras.backend.clear_session()
                        network = tf.keras.models.load_model(output / model_rel, compile=False)
                        estimate = target_scaler.inverse_transform(network.predict(
                            x_test, batch_size=64, verbose=0)).ravel()
                        predicted = prediction_rows(site, architecture, width, seed,
                                                    scenario, site_rows, idx["test"], y,
                                                    estimate, thresholds[site])
                        if {row["target_date"] for row in predicted} != expected_test_dates:
                            raise AssertionError("Mismatched test dates")
                        metric = {"site_number": site, "architecture": architecture,
                                  "scenario": scenario, "units": width, "seed": seed,
                                  **evaluate(predicted)}
                        all_width_test_predictions.extend(predicted)
                        all_width_test_metrics.append(metric)
                        if width == selected_lookup[(site, architecture, scenario)]:
                            test_predictions.extend(predicted)
                            test_metrics.append(metric)
                        del network
    save_csv(output / "test_predictions.csv", PREDICTION_COLUMNS, test_predictions)
    save_csv(output / "all_width_test_predictions.csv", PREDICTION_COLUMNS,
             all_width_test_predictions)
    save_csv(output / "all_width_test_metrics.csv", list(all_width_test_metrics[0]),
             all_width_test_metrics)
    save_csv(output / "persistence_test_predictions.csv",
             PERSISTENCE_COLUMNS, persistence_test)
    save_csv(output / "selected_test_metrics.csv", list(test_metrics[0]), test_metrics)
    test_summary = selected_test_summary(test_metrics, sites, architectures, seeds, test_predictions)
    save_csv(output / "selected_test_summary.csv", list(test_summary[0]), test_summary)
    persistence_metrics = []
    for split, predictions in (("validation", persistence_validation), ("test", persistence_test)):
        for site in (*sites, "overall"):
            group = [row for row in predictions if site == "overall" or row["site_number"] == site]
            persistence_metrics.append({"site_number": site, "split": split, **evaluate(group)})
    save_csv(output / "persistence_metrics.csv", list(persistence_metrics[0]), persistence_metrics)
    config["all_width_test_reported_after_validation_selection"] = True
    (output / "run_config.json").write_text(json.dumps(config, indent=2))
    print(f"Wrote {len(trials)} validation trials and {len(test_metrics)} selected test scores to {output}")


if __name__ == "__main__":
    main()

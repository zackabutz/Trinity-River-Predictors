# Trinity River streamflow pipeline

This project contains data from the following stations:
Rosser (`08062500`), Trinidad (`08062700`), and Goodrich (`08066250`). It uses
daily mean discharge (USGS parameter `00060`, statistic `00003`) and NOAA
GHCN-Daily weather. Each row forecasts the next calendar day's mean flow from
information dated on or before the feature date.

## Project layout

- `notebook/` contains the five Jupyter notebooks for exploration, plots, and
  model evaluation. Open them from this project folder or from `notebook/`.
- `requirements/` contains the CPU, GPU, EDA, and notebook dependency files.
- `docx/` contains the project presentation PDF.
- `data/` holds downloaded inputs and generated results. It is ignored by Git.
- The Python scripts and this README remain in the project folder.

## Run

From this folder, with Python 3.10+:

```bash
python retrieve_data.py --start 2005-01-01 --end 2025-12-31
python -m venv .venv
.venv/bin/python -m pip install -r requirements/requirements.txt
.venv/bin/python train_models.py
```

The requirements use TensorFlow's CPU-only build. If this folder's virtual
environment already has the general `tensorflow` package installed, the run
will still complete on CPU but may print CUDA discovery messages. To replace
that package without rebuilding the environment:

```bash
.venv/bin/python -m pip uninstall tensorflow
.venv/bin/python -m pip install -r requirements/requirements.txt
```

The retrieval script uses only Python's standard library. Use `--output-dir`
to place data elsewhere, `--refresh` to redownload cached NOAA station files,
and `--help` to see station radius and minimum coverage settings. By default it
checks nearby stations in distance order and selects the nearest with at least
80% complete precipitation and max/min temperature days in the requested
period. It uses NOAA's element inventory to screen candidates, then downloads
compressed station CSV files to verify actual daily coverage.
`data/raw/station_mapping.csv` records the station selected for each
gage. A station is never silently substituted after the model has been built;
inspect the mapping and coverage before treating results as final.

`train_models.py --prepare-only` writes `data/models/model_input.csv` and split
dates without ML packages. The full run fits **separate models at each gage**:
persistence, linear regression, gradient boosting, random forest, SVR, and
LSTM. It writes held-out validation and test predictions plus MAE, RMSE, RAE,
and R² to `data/models/`, and saves fitted models under `data/models/fitted/`.
`predictions.csv` is ordered by target date and gage, with one row per model.
Its `persistence` rows deliberately set `predicted_cfs` to `prior_day_cfs`;
the other rows are fitted-model forecasts for the same target date.
Open [`notebook/plot_monthly_predictions.ipynb`](notebook/plot_monthly_predictions.ipynb)
to chart actual and predicted daily flow
for a chosen gage, one or more models, year, and month. Set `MODELS` to a list
such as `["random_forest", "gradient_boosting", "persistence"]`; each model
appears with its monthly MAE. The notebook reads the saved CSV directly. If it
uses this project's virtual environment as its kernel, install its plotting
packages with
`.venv/bin/python -m pip install -r requirements/notebook-requirements.txt`.
The default split uses the earliest 70% of target
dates for training, next 15% for validation, and last 15% for testing. You can
instead provide `--train-end YYYY-MM-DD --val-end YYYY-MM-DD`.

Features include flow lags, rolling flow statistics, current and previous
precipitation, precipitation totals, temperature, seasonality, and site
attributes. Snow is used when present; the empty local pressure fields are
excluded. Missing
predictors are imputed from **training rows only**; missing discharge targets
and flow-history gaps are never filled. The LSTM receives consecutive
`--lstm-days` windows of these same features. A target dated `t+1` is built
from data dated through `t`; no random row split is used.

## Data and interpretation notes

- USGS discharge is in cubic feet per second. GHCN precipitation and snow are
  converted to millimeters, temperature to Celsius, and pressure to hPa.
- The model assumes a forecast is issued after day `t` USGS and NOAA daily
  observations become available. GHCN reports can arrive later than the
  observation day, so this is a historical next-day comparison rather than an
  operational real-time flood warning model.
- One nearby weather station does not represent rainfall over the whole
  upstream watershed. Review station distances and storm errors by gage.
- The scripts train fixed example model settings. Hyperparameter search and
  final plots remain separate analysis tasks; compare validation scores before
  interpreting the test results.

Sources: [USGS Water Data API](https://api.waterdata.usgs.gov/docs/ogcapi/),
[USGS migration guide](https://api.waterdata.usgs.gov/docs/ogcapi/migration/),
[GHCN-Daily format and units](https://www.ncei.noaa.gov/pub/data/ghcn/daily/readme.txt),
and [GHCN station CSV layout](https://www.ncei.noaa.gov/pub/data/ghcn/daily/readme-by_station.txt).

## Headwater precipitation comparison

Run `compare_headwater_weather.py` after `retrieve_data.py` to test whether
upstream rain gauges improve next-day flow forecasts:

```bash
.venv/bin/python compare_headwater_weather.py
```

When the notebook snapshot is absent, the script retrieves four NOAA
GHCN-Daily stations. It writes their locations and actual 2005–2025
precipitation coverage to
`data/headwater_comparison/stations.csv`, and compares baseline features with
each fork's rain features separately and all four together. Its default models
are linear regression and gradient boosting; add `--models random_forest` to
run the slower forest comparison. Results are in `metrics.csv` and
`predictions.csv`. A **negative** `mae_change_vs_baseline_cfs` means the added
station helped. Validation and test rows, split dates, training settings, and
target observations are identical across scenarios. Inspect validation scores
when selecting features and use test scores for the final assessment.

The chosen precipitation stations are Antelope (West Fork), Mineral Wells AP
(Clear Fork), Gainesville 5 ENE (Elm Fork), and Sherman (East Fork). Some nearby
stations report precipitation but no temperature; this comparison adds only
rainfall from the headwater stations and retains the original local weather
features. The Elm station is farther from its source than the others because
the closer Bonita 7NW station has substantial gaps in this period. Distances
are straight-line distances to approximate source points, **not** proof that
each station lies within its fork's watershed. Daily GHCN precipitation may
be reported for an observer's 24-hour period rather than the same calendar-day
interval as USGS flow; this remains a retrospective experiment, not an
operational forecast.

Source locations: [West Fork](https://www.tshaonline.org/handbook/entries/west-fork-of-the-trinity-river),
[Clear Fork](https://www.tshaonline.org/handbook/entries/clear-fork-of-the-trinity-river),
[Elm Fork](https://www.tshaonline.org/handbook/entries/elm-fork-of-the-trinity-river),
[East Fork](https://www.tshaonline.org/handbook/entries/east-fork-of-the-trinity-river).

## Matched recurrent and classical model comparison

To train baseline and four-headwater versions of both LSTM and GRU for every
gage, alongside persistence, linear regression, gradient boosting, random
forest, and SVR, run:

```bash
.venv/bin/python compare_recurrent_models.py
```

The script uses the same 14-day history and target dates for every method.
Its default split dates match the earlier headwater experiment. A paired LSTM
or GRU starts from exactly the same weights in both feature scenarios; baseline
inputs have zeroed headwater channels so the network dimensions match. The
script fixes seed 42, disables training-batch shuffling, and enables
deterministic TensorFlow operations. A different `--seed` may be supplied.
Linear regression and SVR have no random state; the two tree methods receive
the same random state in each scenario.

Outputs are under `data/recurrent_comparison/`: `metrics.csv` gives validation
and test MAE, RMSE, R², and high-flow MAE by gage, model, and scenario;
`predictions.csv` has one row per daily prediction; `run_config.json` records
dates, seeds, endpoint counts, per-gage high-flow thresholds, and initial
network-weight hashes. `fitted/` contains the recurrent models and their
training-only preprocessing. High flow means target flow at or above that
gage's 90th percentile **training** flow. Read a comparison by filtering to
one gage, split, and model, then comparing `baseline` with `plus_all`; lower
MAE and RMSE are better. Models are evaluated on exactly the same eligible
target dates. The experiment is retrospective because the NOAA daily reports
may not be available on the observation date.
The metrics file also gives MAE rank within each gage and split, plus changes
from the same model's baseline. Negative change means the headwater inputs
improved that metric.

To keep the earlier results, direct a fresh run using the cleaned notebook
snapshot to a separate folder:

```bash
.venv/bin/python compare_recurrent_models.py --output-dir data/recurrent_comparison_cleaned
```

Open [`notebook/evaluate_recurrent_comparison.ipynb`](notebook/evaluate_recurrent_comparison.ipynb)
to review this run. It verifies
that every model and scenario has the same target dates and actual flows,
checks the paired LSTM/GRU starting-weight hashes, recomputes the saved
scores, and plots per-gage errors and daily predictions. The notebook saves
verified metrics under `data/recurrent_comparison_cleaned/evaluation/`.

## Recurrent size sweep on a Windows NVIDIA machine

`sweep_recurrent_size.py` tests LSTM and GRU widths of 16, 32, and 64 units
with baseline and all-four-headwater inputs, using paired seeds 42, 43, and
44 at each gage. The full default run is 108 neural fits. It keeps the same
14-day windows, splits, batch size 64, 30-epoch limit, and early stopping as
the matched comparison. Every baseline/headwater pair at a given width and
seed starts from identical weights. The script saves per-epoch loss histories
and validation predictions for all trials. It chooses the width with the
lowest mean validation MAE across seeds separately for each gage, architecture,
and feature scenario; **only then** does it evaluate all widths on the test
period for reporting. Selected-model test summaries remain separate, and
test scores are never used to choose widths. Persistence predictions and
metrics use the same sequence endpoints. Output is under `data/size_sweep/`,
including `trials.csv`, `validation_summary.csv`, `selected_widths.csv`,
`all_width_test_predictions.csv`, `persistence_metrics.csv`,
`selected_test_metrics.csv`, `selected_test_summary.csv`, model files,
histories, data hashes, and device information.

For a local one-seed comparison of every width against persistence, run:

```bash
.venv/bin/python sweep_recurrent_size.py --units 16 32 64 --seeds 42 --epochs 30 --output-dir data/recurrent_widths_seed42
```

Open [`notebook/evaluate_recurrent_widths.ipynb`](notebook/evaluate_recurrent_widths.ipynb)
to inspect validation and test MAE,
RMSE, and high-flow MAE for 16-, 32-, and 64-unit LSTM/GRU models beside
persistence, on the same dates. The notebook checks paired starting weights,
target-date alignment, and validation-only width selection. This one-seed run
does not estimate variability across seeds; the full 108-fit run remains for
the GPU machine.

The current `requirements/requirements.txt` installs TensorFlow's CPU build.
For an NVIDIA GPU on Windows, use WSL2 Ubuntu and the separate
`requirements/requirements-gpu.txt`. The
native Windows version of current TensorFlow does not support CUDA GPU
training. See [TensorFlow's installation guide](https://www.tensorflow.org/install/pip).
In **PowerShell as administrator** on the GPU machine, install WSL2 if needed:

```powershell
wsl --install -d Ubuntu
```

Restart if Windows asks. Copy the updated project source to the GPU machine.
The project ignores `data/` in Git, so transfer the exact raw snapshot
separately. From the parent directory of `trinity_pipeline` on this machine:

```bash
tar -czf trinity-raw.tar.gz -C trinity_pipeline data/raw
```

Copy the archive to the GPU machine. You may also copy
`data/recurrent_comparison/metrics.csv` for a reference to the earlier
classical-model results; the sweep itself does not require that file. In WSL2
Ubuntu, from the `trinity_pipeline` folder (change `YOUR_NAME` to your Windows
user name):

```bash
tar -xzf /mnt/c/Users/YOUR_NAME/Downloads/trinity-raw.tar.gz
python3 -m venv .venv-gpu
.venv-gpu/bin/python -m pip install -r requirements/requirements-gpu.txt
nvidia-smi
.venv-gpu/bin/python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

The last command must show a GPU before the full run. The script's
`--require-gpu` flag fails early if it cannot. Time one complete paired
configuration first, then run the sweep:

```bash
time .venv-gpu/bin/python sweep_recurrent_size.py --sites 08062500 --architectures lstm --units 16 --seeds 42 --require-gpu --output-dir data/size_sweep_benchmark
time .venv-gpu/bin/python sweep_recurrent_size.py --require-gpu
```

Use a new `--output-dir` for any rerun; the script refuses to overwrite a
nonempty output directory. TensorFlow deterministic operations are enabled to
support paired comparisons, but results need not match bit for bit between
CPU and GPU or across TensorFlow versions. They can also slow GPU training.
[TensorFlow's determinism documentation](https://www.tensorflow.org/api_docs/python/tf/config/experimental/enable_op_determinism)

## Explore the combined data

`eda_combined_data.py` joins the same usable next-day USGS flow rows, local NOAA
weather features, and all four headwater rainfall feature sets used by the
models. It does **not** impute missing values or train a model. Install the
plotting dependencies and run it from this folder:

```bash
.venv/bin/python -m pip install -r requirements/eda-requirements.txt
.venv/bin/python eda_combined_data.py
```

Outputs are under `data/eda_combined/`: the joined `combined_features.csv`,
station metadata, data-quality and monthly summary tables, rainfall-lag and
between-station correlations, six PNG plots, and `EDA_REPORT.md`. Flow
distributions and missingness are shown by chronological split. Rainfall-to-flow
relationships use **training rows only** by default so exploratory feature
selection does not inspect validation or test targets. Use
`--analysis-split all` only for descriptive review, or choose a specific split.
`--max-rain-lag` controls the rainfall lag range (default: 0–14 days).
Correlations describe association, not causal runoff response or operational
forecast availability.

For an interactive version, open
[`notebook/eda_combined_data.ipynb`](notebook/eda_combined_data.ipynb) with this
project's `.venv` as the Jupyter kernel. Install
`requirements/notebook-requirements.txt` if the kernel
and plotting packages are missing. Change `ANALYSIS_SPLIT`, `MAX_RAIN_LAG`, or
`FOCUS_SITE` in the first code cell, then run all cells. It displays the tables
and six figures inline and writes its own outputs to
`data/eda_combined_notebook/`.

## Evaluate baseline and headwater models on matched dates

The following two runs use the cleaned notebook snapshot when it exists. The
classical run fits persistence, linear regression, gradient boosting, random
forest, and SVR for the baseline and all-four-headwater scenarios. The
recurrent run fits paired 32-unit LSTM and GRU models at seed 42; it uses the
same 14-day window and 30-epoch limit as the existing recurrent experiments.
The older `compare_recurrent_models.py` run is not needed.

```bash
.venv/bin/python compare_headwater_weather.py --models persistence linear_regression gradient_boosting random_forest svr --scenarios baseline plus_all --output-dir data/headwater_paired
.venv/bin/python sweep_recurrent_size.py --units 32 --seeds 42 --epochs 30 --output-dir data/recurrent_paired_32
```

Open [`notebook/evaluate_headwater_models.ipynb`](notebook/evaluate_headwater_models.ipynb)
and run all cells. It verifies matching
actual flows and target dates, restricts classical predictions to dates with a
complete recurrent sequence, and reports validation and test MAE, RMSE, R²,
and high-flow MAE. It also plots a selected month and saves matched metrics
and predictions under `data/headwater_evaluation/`. The 32-unit, one-seed run
is a fixed configuration comparison, not the full size sweep.

After the notebook runs, `train_models.py`, `compare_headwater_weather.py`,
`compare_recurrent_models.py`, and `sweep_recurrent_size.py` automatically use
`data/eda_combined_notebook/combined_features.csv` and its saved headwater
station metadata. This snapshot contains the notebook's cleaned features,
including the four headwater rainfall series, but omits the empty local
pressure fields. Each training script recomputes its own chronological split
from target dates; the snapshot's split label is ignored. If the snapshot is
absent, the scripts rebuild the same examples from `data/raw/`. Rerun the
notebook after updating raw data so the saved snapshot stays current. An
incomplete snapshot raises an error with instructions to rerun the notebook.

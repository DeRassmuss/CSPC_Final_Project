# CSPC Final Project — Beijing–Madrid PM2.5 Forecasting

Project goal: build a clear, reproducible day-ahead PM2.5 forecasting study and compare how well models trained in one city transfer to the other.

The project will train a separate model on each city and test whether it transfers:

- Beijing → Madrid
- Madrid → Beijing

Each forecast contains the next 24 hourly PM2.5 values, using the previous seven days of shared pollutant measurements. The cross-city tests are zero-shot: the model is not fine-tuned on the destination city.

## Files

- `Beijing_AirQuality_2013-2017.csv` — hourly measurements for one Beijing station.
- `Madrid_AirQuality_2013-2017.csv` — transformed hourly measurements for 24 Madrid stations.
- `main.py` — implementation checklist and TODOs.
- `environment.yml` — reproducible conda environment, including CPU PyTorch.
- `results/` — forecasts, plots, and metric tables created by the completed workflow.

Only six Madrid stations have PM2.5 measurements: `28079024`, `28079047`, `28079038`, `28079048`, `28079008`, and `28079050`. Use these for PM2.5 experiments. The shared model features are PM2.5, PM10, SO2, NO2, CO, and O3. Convert Beijing CO to mg/m3 before comparing it with Madrid CO.

## Setup

For a fresh install:

    conda env create -f environment.yml

For the existing `final_project` environment:

    conda env update -n final_project -f environment.yml

Then activate it:

    conda activate final_project

Read the Obsidian implementation note for the detailed guide. `main.py` is intentionally scaffolded with TODOs and will run after they are implemented.

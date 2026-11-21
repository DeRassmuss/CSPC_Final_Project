# CSPC Final Project — Beijing–Madrid PM2.5 Forecasting

The project will train a GRU neural network to forecast the next 24 hourly PM2.5 values from the previous 168 hours of six shared measurements: PM2.5, PM10, SO2, NO2, CO, and O3.

It will train two separate GRU networks, one per source city. Each trained network is evaluated on both cities, producing four results:

- Beijing → Beijing
- Madrid → Madrid
- Beijing → Madrid
- Madrid → Beijing

For each result, the first city is where the network was trained and the second city is where it is evaluated. Each network is trained once, then reused with the same weights and scalers for both evaluations. Training uses data through 2015, validation uses 2016, and the test period is January–February 2017, the last two months shared by both datasets.

The final comparison uses neural-network MAE only. The program will not calculate another forecasting method or create graphs.

## Files

- `Beijing_AirQuality_2013-2017.csv` — original Beijing measurements.
- `Beijing_AirQuality_prepared.csv` — prepared hourly Beijing measurements with the six shared pollutant columns.
- `prepare_beijing_data.py` — one-time Beijing data preparation script.
- `Madrid_AirQuality_2013-2017.csv` — original hourly measurements from Madrid stations.
- `Madrid_AirQuality_citywide_hourly.csv` — prepared hourly Madrid measurements with the six shared pollutant columns.
- `main.py` — learning scaffold with TODOs for the forecasting workflow.
- `environment.yml` — conda environment, including CPU PyTorch.
- `results/` — model files, predictions, and the final MAE table after the TODOs are implemented.

## How `main.py` is organized

Fill in the TODOs in this order:

1. `load_cities()` reads the two prepared datasets.
2. `make_windows()` creates examples from 168 past hours and the next 24 PM2.5 values.
3. `fit_source_scalers()` and `scale_windows()` prepare the numbers for the network.
4. `PM25Forecaster` defines the GRU network and its 24-value output.
5. `train_model()` adjusts the network using training examples and checks validation examples.
6. `predict()` forecasts the target city's test examples; `calculate_mae()` measures the error against real PM2.5.
7. `train_and_evaluate_source()` trains one network and evaluates it on both cities; `main()` calls it twice and prints four MAE values.

## Setup

For a fresh install:

    conda env create -f environment.yml

For the existing `final_project` environment:

    conda env update -n final_project -f environment.yml

Then activate it:

    conda activate final_project

The prepared datasets are already in this folder. You do not need to run the data-preparation scripts before implementing `main.py`.

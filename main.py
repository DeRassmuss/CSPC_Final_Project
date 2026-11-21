"""TODO scaffold for Beijing-Madrid next-day PM2.5 neural-network experiments.

Fill in the TODOs from top to bottom. The program uses only the GRU neural
network and reports its MAE on the last two shared months of data.
"""
import os
import copy

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")
BEIJING_FILE = os.path.join(PROJECT_DIR, "Beijing_AirQuality_2013-2017.csv") # from 1 march to 28 february
MADRID_FILE = os.path.join(PROJECT_DIR, "Madrid_AirQuality_2013-2017.csv")

# These six pollutant measurements are available in both prepared datasets.
FEATURES = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3"]
TARGET = "PM2.5"
LOOKBACK_HOURS = 168
FORECAST_HOURS = 24

# Train on 2013-2015, choose the best training version using 2016,
# and evaluate on January-February 2017 (the last two shared months).
TRAIN_START = pd.Timestamp("2013-03-08 00:00:00")
TRAIN_END = pd.Timestamp("2015-12-31 23:00:00")
VALIDATION_START = pd.Timestamp("2016-01-01 00:00:00")
VALIDATION_END = pd.Timestamp("2016-12-31 23:00:00")
TEST_START = pd.Timestamp("2017-01-01 00:00:00")
TEST_END = pd.Timestamp("2017-02-28 23:00:00")

SEED = 67 # SIX SEVEN
BATCH_SIZE = 128
HIDDEN_SIZE = 32
MAX_EPOCHS = 100
PATIENCE = 8


def load_cities() -> dict[str, pd.DataFrame]:
    """Load the prepared hourly Beijing and Madrid CSVs.

    TODO:
    1. Read both CSV files and parse the `datetime` column as dates.
    2. Keep only `datetime` and the columns in FEATURES. Ignore extra columns
       such as `station_id`; each file has one row for each hour.
    3. Check that datetime and every column in FEATURES exist.
    4. Convert FEATURES to numbers, sort each table by datetime, and check that
       there is no duplicate datetime.
    5. Return {"Beijing": beijing, "Madrid": madrid}.
    """
    raise NotImplementedError("TODO: implement load_cities")


def make_windows(
    data: pd.DataFrame,
    feature_medians: pd.Series,
    period_start: pd.Timestamp,
    period_end: pd.Timestamp,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    
    """Make examples: 168 past hours of six features -> next 24 hours of PM2.5.

    TODO:
    1. Each city file is one time series; set datetime as its index and sort it.
    2. Make the timeline hourly; reindexing adds rows for missing timestamps.
    3. Fill missing input FEATURES with feature_medians from the source training
       data. Do not fill missing future PM2.5 answers; skip those examples.
    4. Try a forecast start at every midnight. Keep it only when all 24 answer
       hours fit inside period_start..period_end.
    5. X is the 168 hours BEFORE the forecast start. y is PM2.5 for the next 24
       hours. Return (X, y, forecast_dates) as NumPy arrays.
       X shape: (number of examples, 168, 6); y shape: (number of examples, 24).
    """
    raise NotImplementedError("TODO: implement make_windows")


def fit_source_scalers(
    X_train: np.ndarray,
    y_train: np.ndarray,
) -> tuple[StandardScaler, StandardScaler]:
    
    """Fit number scalers using source-city training examples only.

    TODO:
    1. Fit one StandardScaler to the six input features. Flatten X_train to
       (all training hours, 6) for fitting.
    2. Fit another StandardScaler to the PM2.5 training answers y_train.
    3. Return both scalers. Do not fit them on validation or target-city data.
    """
    raise NotImplementedError("TODO: implement fit_source_scalers")


def scale_windows(
    X: np.ndarray,
    y: np.ndarray | None,
    feature_scaler: StandardScaler,
    target_scaler: StandardScaler,
) -> tuple[np.ndarray, np.ndarray | None]:
    
    """Scale input/output arrays with scalers already fitted on source training.

    TODO:
    1. Flatten X's first two dimensions, apply feature_scaler, then reshape X.
    2. Flatten y, apply target_scaler, then reshape y back to its old shape.
    3. Return float32 NumPy arrays. y may be None when scaling test inputs only.
    """
    raise NotImplementedError("TODO: implement scale_windows")


class PM25Forecaster(nn.Module):

    """GRU that reads one week and returns 24 hourly PM2.5 predictions."""

    def __init__(self, n_features: int = len(FEATURES)) -> None:
        super().__init__()
        # TODO 1: create nn.GRU with input_size=n_features, hidden_size=HIDDEN_SIZE,
        #         and batch_first=True.
        # TODO 2: create nn.Linear from HIDDEN_SIZE to FORECAST_HOURS.
        raise NotImplementedError("TODO: create the GRU and output layer")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO: run x through the GRU, take its output for the last input hour,
        #       then pass it through the linear layer. Return shape (batch, 24).
        raise NotImplementedError("TODO: implement the forward pass")


def train_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_validation: np.ndarray,
    y_validation: np.ndarray,
    seed: int,
) -> tuple[PM25Forecaster, int, float]:
    
    """Train on source-city windows and keep the best validation version.

    TODO:
    1. Set the PyTorch seed; create PM25Forecaster, Adam(lr=0.001), and MSELoss.
    2. Convert arrays to tensors and make a shuffled DataLoader with BATCH_SIZE.
    3. For each batch: clear old gradients, predict, calculate loss, call
       loss.backward(), then optimizer.step().
    4. After each epoch, calculate MSE on validation data without updating the
       model. Save a copy of the weights when validation loss improves.
    5. Stop after MAX_EPOCHS or PATIENCE epochs without improvement. Reload the
       best weights and return (model, best_epoch, best_validation_loss).
       Validation data always comes from source city.
    """
    raise NotImplementedError("TODO: implement train_model")


def predict(
    model: PM25Forecaster,
    X: np.ndarray,
    feature_scaler: StandardScaler,
    target_scaler: StandardScaler,
) -> np.ndarray:
    
    """Predict 24 PM2.5 values and return them in the original units.

    TODO:
    1. Scale X using the source-city feature_scaler.
    2. Run model in evaluation mode under torch.no_grad().
    3. Inverse-transform predictions with target_scaler and reshape to (samples, 24).
    4. Replace negative predictions with zero and return a NumPy array.
    """
    raise NotImplementedError("TODO: implement predict")


def calculate_mae(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Calculate mean absolute error in PM2.5 micrograms per cubic metre.

    TODO: return mean(abs(actual - predicted)) over every test day and hour.
    """
    raise NotImplementedError("TODO: implement calculate_mae")


def train_and_evaluate_source(
    source_city: str,
    city_data: dict[str, pd.DataFrame],
    seed: int,
) -> dict[str, float]:
    
    """Train one city model, then evaluate the same model on both cities.

    TODO:
    1. Find feature medians from source-city rows through TRAIN_END.
    2. Use make_windows for source training and source validation.
    3. Fit scalers on source training windows only.
    4. Train one PM25Forecaster on source data and select its best epoch using
       source validation data.
    5. Keep this same model and the same scalers fixed. For Beijing and Madrid,
       make test windows for January-February 2017, predict PM2.5, and calculate
       MAE against that city's real PM2.5.
    6. Save this one trained model and each city's predictions under RESULTS_DIR.
       Return a dictionary mapping each test city to its MAE. Do not fine-tune on
       the test city, train another type of model, make a baseline, or plot.
    """
    raise NotImplementedError(f"TODO: implement model trained on {source_city}")


def main() -> None:
    
    """Train two city models and print their four MAE values."""
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(2)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # TODO: load both prepared city datasets with load_cities().
    # TODO: train one model on Beijing and one model on Madrid by calling
    #       train_and_evaluate_source(...) twice. Each call evaluates its one
    #       model on both cities, so there are two trainings and four MAE values.
    # TODO: save the four MAE results to results/metrics.csv.
    # TODO: print one final line per experiment, for example:
    #       Beijing -> Beijing   MAE: 54.50 µg/m³
    #       Print no baseline-model score and create no plots.
    raise NotImplementedError("TODO: complete main experiment workflow")


if __name__ == "__main__":
    main()

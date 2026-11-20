"""Day-ahead PM2.5 forecasting and cross-city transfer experiments.

Read the Obsidian project note before filling in the TODOs.
Expected inputs are the two CSV files in this project folder.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


PROJECT_DIR = Path(__file__).resolve().parent
BEIJING_FILE = PROJECT_DIR / "Beijing_AirQuality_2013-2017.csv"
MADRID_FILE = PROJECT_DIR / "Madrid_AirQuality_2013-2017.csv"
RESULTS_DIR = PROJECT_DIR / "results"

# Use only columns measured in both cities, with CO converted to mg/m3 in Beijing.
FEATURES = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3"]
TARGET = "PM2.5"
LOOKBACK_HOURS = 7 * 24
FORECAST_HOURS = 24
MADRID_PM25_STATIONS = [
    "28079024", "28079047", "28079038",
    "28079048", "28079008", "28079050",
]
SEED = 42


def load_beijing_data(path: Path) -> pd.DataFrame:
    """Read Beijing data and return datetime, station_id, and common features.

    TODO:
    1. Read the CSV with pandas (the file may have a UTF-8 BOM).
    2. Build `datetime` from year, month, day, and hour.
    3. Rename weather/pollutant columns to the names in FEATURES.
    4. Convert Beijing CO from micrograms/m3 to milligrams/m3 (divide by 1000).
    5. Add station_id='beijing_aotizhongxin'; keep only needed columns.
    6. Sort by datetime and return the DataFrame.
    """
    raise NotImplementedError("TODO: implement load_beijing_data")


def load_madrid_data(path: Path) -> pd.DataFrame:
    """Read the prepared hourly Madrid CSV and select stations with PM2.5.

    TODO:
    1. Read `datetime` as dates; preserve station_id as text.
    2. Keep the six IDs in MADRID_PM25_STATIONS; 18 other stations have no PM2.5.
    3. Keep datetime, station_id, and FEATURES; coerce pollutant values to numbers.
    4. Sort by station_id and datetime, then return the DataFrame.
    """
    raise NotImplementedError("TODO: implement load_madrid_data")


def prepare_city_data(data: pd.DataFrame) -> pd.DataFrame:
    """Clean one city's series without using future information.

    TODO:
    1. Check for duplicate station/time rows and sort them.
    2. Inspect missing values for every shared feature.
    3. Decide how to handle short input gaps; never invent PM2.5 target labels.
    4. Keep a regular hourly sequence separately for each station.
    5. Return a clean frame with datetime, station_id, and FEATURES.
    """
    raise NotImplementedError("TODO: implement prepare_city_data")


def split_by_time(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create chronological train, validation, and test periods.

    TODO: use fixed dates, never a random row split. Apply the same date boundaries
    in both cities, and make sure no 168-hour input/24-hour target window crosses
    a split boundary.
    """
    raise NotImplementedError("TODO: implement split_by_time")


def make_windows(data: pd.DataFrame, lookback: int, horizon: int):
    """Create X=(samples, past hours, features), y=(samples, forecast hours).

    TODO: create windows within each station independently, so a sequence never
    jumps between stations. X contains the previous `lookback` hours of FEATURES;
    y contains the next `horizon` hours of PM2.5. Skip windows with missing target
    values. Return NumPy arrays and the target timestamps for plotting.
    """
    raise NotImplementedError("TODO: implement make_windows")


def fit_source_scalers(X_train: np.ndarray, y_train: np.ndarray):
    """Fit feature and target scalers on source-city training data only.

    TODO: flatten the time/sample axes for the feature scaler, then reshape back.
    Keep a separate scaler for PM2.5. Never fit or refit these on the destination
    city: that would leak information into the cross-city experiment.
    """
    raise NotImplementedError("TODO: implement fit_source_scalers")


class PM25Forecaster(nn.Module):
    """A small GRU that maps seven days of readings to the next 24 hours."""

    def __init__(self, n_features: int, hidden_size: int = 64, horizon: int = FORECAST_HOURS):
        super().__init__()
        # TODO: create a GRU with batch_first=True and a Linear output layer.
        # The input shape is (batch_size, 168, n_features).
        # The output shape must be (batch_size, 24).
        raise NotImplementedError("TODO: define GRU and output layer")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO: run x through the GRU, take its last hidden output, and map it to 24 values.
        raise NotImplementedError("TODO: implement the forward pass")


def train_model(model, X_train, y_train, X_val, y_val, device):
    """Train with MSE loss and Adam; select the best epoch on source validation.

    TODO: convert arrays to tensors, create mini-batches, run forward/loss/backward/
    optimizer steps, and save the best validation checkpoint. Use early stopping.
    Validation and training must both come from the source city.
    """
    raise NotImplementedError("TODO: implement train_model")


def predict(model, X, feature_scaler, target_scaler, device) -> np.ndarray:
    """Predict the next 24 PM2.5 values and return them in micrograms/m3.

    TODO: scale with source-city scalers, predict in batches, inverse-transform
    the output, and return a NumPy array.
    """
    raise NotImplementedError("TODO: implement predict")


def seasonal_naive(data: pd.DataFrame, horizon: int = FORECAST_HOURS):
    """Baseline: use the same 24 hours from the previous day as tomorrow's forecast.

    TODO: calculate the forecast for the exact test timestamps and station IDs.
    """
    raise NotImplementedError("TODO: implement seasonal_naive")


def evaluate_predictions(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """Return MAE and RMSE in PM2.5 micrograms/m3.

    TODO: compute errors overall and also by forecast hour (1 through 24).
    """
    raise NotImplementedError("TODO: implement evaluate_predictions")


def run_experiment(source_city: str, target_city: str, city_data: dict[str, pd.DataFrame]):
    """Train on one city; evaluate zero-shot on the other city.

    TODO:
    1. Split the source city by date; create training/validation windows.
    2. Fit all scalers on source training windows only.
    3. Train a fresh PM25Forecaster using source-city data.
    4. Apply the source scalers to the target city's test windows; do not fine-tune.
    5. Compare against the target city's seasonal-naive baseline.
    6. Save metrics and a forecast plot under RESULTS_DIR.
    """
    raise NotImplementedError(f"TODO: implement {source_city} -> {target_city}")


def main() -> None:
    """Run both cross-city directions after the TODOs are implemented."""
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    RESULTS_DIR.mkdir(exist_ok=True)

    # TODO: load and prepare both cities; check that the expected files exist.
    # TODO: run Beijing -> Madrid and Madrid -> Beijing as separate experiments.
    # TODO: also run in-city reference experiments so transfer loss has context.
    # TODO: save a compact results table (MAE/RMSE per city and direction).
    raise NotImplementedError("TODO: complete main experiment workflow")


if __name__ == "__main__":
    main()

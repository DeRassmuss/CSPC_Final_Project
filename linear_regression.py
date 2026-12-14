import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

POLLUTANTS = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3"]
FEATURES = POLLUTANTS + ["hour_sin", "hour_cos"]   # PM2.5 must stay first
WEEK = 24                # Last 24h (input)
WINDOW = WEEK + 24       # Last 24h + 24h we have to predict


def load(path):
    df = pd.read_csv(path)
    df[POLLUTANTS] = np.log1p(df[POLLUTANTS].interpolate(limit=6, limit_direction="both"))

    hours = pd.to_datetime(df["datetime"]).dt.hour
    df["hour_sin"] = np.sin(2 * np.pi * hours / 24)
    df["hour_cos"] = np.cos(2 * np.pi * hours / 24)

    split = int(len(df) * 0.8)
    return df[:split], df[split:]       # train 80%, test 20%


def make_xy(df):
    values = df[FEATURES].to_numpy()
    times = df["datetime"].to_numpy()
    X, y, t = [], [], []

    for i in range(len(df) - WINDOW + 1):
        window = values[i : i + WINDOW]
        if np.isnan(window).any():
            continue
        X.append(window[:WEEK].reshape(-1))   # 24h x 8 features
        y.append(window[WEEK:, 0])            # next 24h of PM2.5
        t.append(times[i + WEEK])             # time of the first predicted hour

    return np.array(X), np.array(y), pd.to_datetime(t)


def test(model, df, name):
    X, y, t = make_xy(df)
    y = np.expm1(y)                           # back from log
    y_pred = np.expm1(model.predict(X))

    smape = np.mean(200 * np.abs(y - y_pred) / (np.abs(y) + np.abs(y_pred) + 0.00000001))
    print(
        f"{name:<17} | "
        f"{mean_absolute_error(y, y_pred):>7.2f} | "
        f"{mean_squared_error(y, y_pred):>7.2f} | "
        f"{r2_score(y, y_pred):>6.3f} | "
        f"{smape:>5.2f}%"
    )

    plt.figure(figsize=(18, 8))
    plt.plot(t, y[:, 0], label="Actual")
    plt.plot(t, y_pred[:, 0], label="Predicted")
    plt.title(f"{name}: Actual vs Predicted PM2.5")
    plt.xlabel("Time")
    plt.ylabel("PM2.5")
    plt.legend()
    plt.grid(True)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(f"results/LR_prediction_{name}.png", dpi=300)


def main():
    data = {
        "Beijing": load("dataset/Beijing_AirQuality_2013-2017.csv"),
        "Madrid": load("dataset/Madrid_AirQuality_2013-2017.csv"),
    }

    print(f"{'TEST':<17} | {'MAE':>7} | {'MSE':>7} | {'R2':>6} | sMAPE")

    for city, other in (("Beijing", "Madrid"), ("Madrid", "Beijing")):
        X_train, y_train, _ = make_xy(data[city][0])

        model = LinearRegression()
        model.fit(X_train, y_train)

        test(model, data[city][1], city)                       # same city
        test(model, data[other][1], f"{city}_on_{other}")      # other city

    plt.show()


if __name__ == "__main__":
    main()
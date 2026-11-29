import numpy as np
import pandas as pd



FEATURES = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3"]
TARGET = "PM2.5"
ALFA = 0.7

df = pd.read_csv("Beijing_AirQuality_2013_2017")


delta_out = 0
e = 0
rng = np.random.default_rng()
w_1 = rng.random((32, 1008), dtype=np.float32)
w_2 = rng.random((24, 32), dtype=np.float32)
neu = np.zeros(1064, dtype=np.float32)


def func(x):
    return 1 / (1 + np.exp(-x))

def delta(e, y):
    # Выход слоя: 1000 * sigmoid(z), поэтому производная равна
    # y * (1 - y / 1000), где y — уже масштабированный выход.
    return e * y * (1 - y / 1000)

def answer():

    for i in range(32):
        neu[1008+i] = np.sum(neu[:1008] * w_1[i])
    neu[1008:1040] = func(neu[1008:1040])


    for i in range(24):
        neu[1040+i] = np.sum(neu[1008:1040] * w_2[i])
    neu[1040:] = func(neu[1040:]) * 1000

def scales():

    hidden = neu[1008:1040]
    hidden_delta = np.zeros(32, dtype=np.float32)
    
    for hidden_i in range(32):
        for output_i in range(24):
            hidden_delta[hidden_i] += w_2[output_i, hidden_i] * delta_out[output_i]

        hidden_delta[hidden_i] *= hidden[hidden_i] * (1 - hidden[hidden_i])

    w_2 += ALFA * np.outer(delta_out, hidden)
    w_1 += ALFA * np.outer(hidden_delta, neu[:1008])
    
for i in range(100000):
    k = np.random.randint(0, 34872)
    df_8d = df.iloc[k:192+k]
    df_7d = df_8d[:168].to_numpy().flatten()
    df_7d = func(df_7d)
    arr_ans = df_8d[168:]["PM2.5"]
    
    neu[:1008] = df_7d
    answer()

    e = arr_ans - neu[1040:]
    delta_out = delta(e, neu[1040:])
    scales()
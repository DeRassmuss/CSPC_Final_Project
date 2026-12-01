import numpy as np
import pandas as pd


FEATURES = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3"]
TARGET = "PM2.5"
WINDOW = 192
WEEK = 168
ALFA = 0.5


df = pd.read_csv("Beijing_AirQuality_2013-2017.csv") 
len_train = int(len(df) * 0.8)
df_train = df[:len_train] # 80% of dataset 
df_test = df[len_train:] # 20 % of dataset


expected = np.zeros(24, dtype=np.float32)
delta_out = 0
e = 0

rng = np.random.default_rng()

w_0 = rng.integers(-99, 100, size=(32, 1008))/100 
w_1 = rng.integers(-99, 100, size=(32, 32))/100 
w_2 = rng.integers(-99, 100, size=(24, 32))/100 

neu_inp = np.zeros(1008, dtype=np.float32)
neu_hidd0 = np.zeros(32, dtype=np.float32)
neu_hidd1 = np.zeros(32, dtype=np.float32)
neu_out = np.zeros(24, dtype=np.float32)

bias_0 = np.zeros(32, dtype=np.float32)
bias_1 = np.zeros(32, dtype=np.float32)
bias_2 = np.zeros(24, dtype=np.float32)


def sigm(x): # sigmoid
    return 1 / (1 + np.exp(-x))


def normalize(arr, FEATURE): # we need to scale every value before putting in input neurons
    global df_train
    return (arr - np.min(df_train[FEATURE])) / (np.max(df_train[FEATURE]) - np.min(df_train[FEATURE]))

def denormalize(arr, FEATURE):
    global df_train
    return arr * (np.max(df_train[FEATURE]) - np.min(df_train[FEATURE])) + np.min(df_train[FEATURE])


def load_data(df, i):

    if not df[i:WINDOW+i][FEATURES].isna().to_numpy().any():
        
        df_7d = df[i:WEEK+i][FEATURES].copy() # make table of 168 hours with FEATURES
        expected = normalize(df[WEEK+i:WEEK+i+24][TARGET], TARGET).to_numpy(dtype=np.float32) # table values of 24 predicted PM2.5 

        for FEATURE in FEATURES:
            df_7d[FEATURE] = normalize(df_7d[FEATURE], FEATURE) # scale every value of table

        arr_7d = df_7d.to_numpy(dtype=np.float32).reshape(1008) # make the input values

        return arr_7d, expected

    
def update_parameters(
    neu_inp_batch,
    neu_hidd0_batch,
    neu_hidd1_batch,
    neu_out_batch,
    expected_batch,
):
    global w_0, w_1, w_2
    global bias_0, bias_1, bias_2

    batch_size = len(neu_inp_batch)

    delta_out = (expected_batch - neu_out_batch) * neu_out_batch * (1 - neu_out_batch)
    delta_hidd1 = (delta_out @ w_2) * neu_hidd1_batch * (1 - neu_hidd1_batch)
    delta_hidd0 = (delta_hidd1 @ w_1) * neu_hidd0_batch * (1 - neu_hidd0_batch)

    w_0 += ALFA * (delta_hidd0.T @ neu_inp_batch) / batch_size
    w_1 += ALFA * (delta_hidd1.T @ neu_hidd0_batch) / batch_size
    w_2 += ALFA * (delta_out.T @ neu_hidd1_batch) / batch_size

    bias_0 += ALFA * delta_hidd0.mean(axis=0)
    bias_1 += ALFA * delta_hidd1.mean(axis=0)
    bias_2 += ALFA * delta_out.mean(axis=0)


def answer(neu_inp_batch):
    neu_hidd0_batch = sigm(neu_inp_batch @ w_0.T + bias_0)
    neu_hidd1_batch = sigm(neu_hidd0_batch @ w_1.T + bias_1)
    neu_out_batch = sigm(neu_hidd1_batch @ w_2.T + bias_2)

    return neu_hidd0_batch, neu_hidd1_batch, neu_out_batch


def MAE_func(expected, neu_out):
    return np.mean(np.abs(expected - neu_out))


def MSE_func(expected, neu_out):
    return np.mean(np.abs(expected - neu_out)**2)


def error(actual, predicted):
    nonzero = actual != 0
    return np.mean(
        np.abs((actual[nonzero] - predicted[nonzero]) / actual[nonzero])
    ) * 100

def make_batches(df, batch_size=32):

    X = []
    Y = []

    for i in range(len(df) - WINDOW + 1):
        window = df.iloc[i : i + WINDOW]

        if window[FEATURES].isna().to_numpy().any():
            continue

        x, target = load_data(df, i)
        X.append(x)
        Y.append(target)

    X = np.asarray(X, dtype=np.float32)
    Y = np.asarray(Y, dtype=np.float32)

    order = rng.permutation(len(X))
    X = X[order]
    Y = Y[order]

    batches = []
    for start in range(0, len(X), batch_size):
        batches.append((
            X[start : start + batch_size],
            Y[start : start + batch_size],
        ))

    return batches

def learn(batches):

    for epoch in range(1000):
        rng.shuffle(batches)
        for batch in batches:
            neu_hidd0_batch, neu_hidd1_batch, neu_out_batch = answer(batch[0])
            update_parameters(batch[0], neu_hidd0_batch, neu_hidd1_batch, neu_out_batch, batch[1])
    print(f"{'=' * 10}  END OF LEARNING PROCESS {'=' * 10}")

def test(batches):
    global TARGET

    for i, batch in enumerate(batches):
        _, _, neu_out_batch = answer(batch[0])
        

        
        print(f"BATCH {i:>8} | {MAE_func(denormalize(batch[1], TARGET), denormalize(neu_out_batch, TARGET)):>5.2f} | {MSE_func(denormalize(batch[1], TARGET), denormalize(neu_out_batch, TARGET)):>5.2f} | {error(denormalize(batch[1], TARGET), denormalize(neu_out_batch, TARGET)):>5.2f}%")
    

learn(make_batches(df_train))
print(f"{'BATCH':>8} | {'MAE':>8} | {'MSE':>8} | {'ERROR':>8}")
test(make_batches(df_test))



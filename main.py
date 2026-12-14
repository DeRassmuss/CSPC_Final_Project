import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

POLLUTANTS = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3"]   
FEATURES = POLLUTANTS + ["hour_sin", "hour_cos"]            
TARGET = "PM2.5"
WEEK = 24                # LAST 24h
WINDOW = WEEK + 24       # WINDOW hours. last 24h and 24h we have to predict 
ALFA = 0.001             # Step 


df_beijing = pd.read_csv("dataset/Beijing_AirQuality_2013-2017.csv") 
df_madrid = pd.read_csv("dataset/Madrid_AirQuality_2013-2017.csv") 


def prepare(df):
    global MIN, MAX 

    # Dataset has empty spaces so we need to fill these gaps 
    df[POLLUTANTS] = np.log1p(df[POLLUTANTS].interpolate(limit=6, limit_direction="both")) 

    # Day time as feature in input
    hours = pd.to_datetime(df["datetime"]).dt.hour
    df["hour_sin"] = np.sin(2 * np.pi * hours / 24) 
    df["hour_cos"] = np.cos(2 * np.pi * hours / 24) 

    len_train = int(len(df) * 0.8) 
    len_val = int(len_train * 0.9)     # Validation for early learning process stop
    df_train = df[:len_val]            # 72% of dataset 
    df_val = df[len_val:len_train]     # 8 % of dataset 
    df_test = df[len_train:]           # 20 % of dataset 

    MIN = df_train[FEATURES].min()   # Calculate it once for scale func 
    MAX = df_train[FEATURES].max()

    return df_train, df_val, df_test 


expected = np.zeros(24, dtype=np.float32)
delta_out = 0
e = 0

rng = np.random.default_rng()


def init_weights(): 
    global w_0, w_1, w_2, bias_0, bias_1, bias_2 
    global adam_m, adam_v, adam_t 

    # The most effective way to make first weights 
    w_0 = rng.normal(0, 1 / np.sqrt(WEEK * len(FEATURES)), size=(32, 192))
    w_1 = rng.normal(0, 1 / np.sqrt(32), size=(32, 32))
    w_2 = rng.normal(0, 1 / np.sqrt(32), size=(24, 32))

    bias_0 = np.zeros(32)
    bias_1 = np.zeros(32)
    bias_2 = np.zeros(24)

    adam_m, adam_v, adam_t = {}, {}, 0    # Memory Adam 


# 192 of input neurons 
# 2 layers of 32 hidden neurons 
# 24 of output neurons 
neu_inp = np.zeros(192, dtype=np.float32) 
neu_hidd0 = np.zeros(32, dtype=np.float32)
neu_hidd1 = np.zeros(32, dtype=np.float32)
neu_out = np.zeros(24, dtype=np.float32)


def sigm(x): # sigmoid
    return 1 / (1 + np.exp(-x))

def normalize(arr, FEATURE): # We need to scale every value before putting in input neurons
    return (arr - MIN[FEATURE]) / (MAX[FEATURE] - MIN[FEATURE])

def denormalize(arr, FEATURE): # After we used log we have to make as it was before 
    return np.expm1(arr * (MAX[FEATURE] - MIN[FEATURE]) + MIN[FEATURE])


def load_data(df, i):

    if not df[i:WINDOW+i][FEATURES].isna().to_numpy().any(): 
        
        df_7d = df[i:WEEK+i][FEATURES].copy() # make table of WEEK hours (24h) with FEATURES
        expected = normalize(df[WEEK+i:WEEK+i+24][TARGET], TARGET).to_numpy(dtype=np.float32) # table values of 24 predicted PM2.5 

        for FEATURE in FEATURES:
            df_7d[FEATURE] = normalize(df_7d[FEATURE], FEATURE)

        arr_7d = df_7d.to_numpy(dtype=np.float32).reshape(-1) 

        return arr_7d, expected


def adam_step(name, param, grad): # Adam algorithm for learning process
    m = adam_m.setdefault(name, np.zeros_like(param))
    v = adam_v.setdefault(name, np.zeros_like(param))
    m *= 0.9
    m += 0.1 * grad
    v *= 0.999
    v += 0.001 * grad ** 2
    param += ALFA * (m / (1 - 0.9 ** adam_t)) / (np.sqrt(v / (1 - 0.999 ** adam_t)) + 0.0000001)

    
def update_parameters( # Backpropagation algorithm
    neu_inp_batch,
    neu_hidd0_batch,
    neu_hidd1_batch,
    neu_out_batch,
    expected_batch,
):
    global w_0, w_1, w_2
    global bias_0, bias_1, bias_2
    global adam_t
    adam_t += 1

    batch_size = len(neu_inp_batch) # len of batch 

    delta_out = (expected_batch - neu_out_batch) * neu_out_batch * (1 - neu_out_batch)
    delta_hidd1 = (delta_out @ w_2) * neu_hidd1_batch * (1 - neu_hidd1_batch)
    delta_hidd0 = (delta_hidd1 @ w_1) * neu_hidd0_batch * (1 - neu_hidd0_batch)

    # Change weights by using mean error of batch 
    adam_step("w_0", w_0, (delta_hidd0.T @ neu_inp_batch) / batch_size)
    adam_step("w_1", w_1, (delta_hidd1.T @ neu_hidd0_batch) / batch_size)
    adam_step("w_2", w_2, (delta_out.T @ neu_hidd1_batch) / batch_size)

    # Change bias of model 
    adam_step("bias_0", bias_0, delta_hidd0.mean(axis=0))
    adam_step("bias_1", bias_1, delta_hidd1.mean(axis=0))
    adam_step("bias_2", bias_2, delta_out.mean(axis=0))


def answer(neu_inp_batch): # Calculating batch of output neurons
    neu_hidd0_batch = sigm(neu_inp_batch @ w_0.T + bias_0)
    neu_hidd1_batch = sigm(neu_hidd0_batch @ w_1.T + bias_1)
    neu_out_batch = sigm(neu_hidd1_batch @ w_2.T + bias_2)

    return neu_hidd0_batch, neu_hidd1_batch, neu_out_batch


def MAE_func(expected, neu_out): # Difference
    return np.mean(np.abs(expected - neu_out))

def MSE_func(expected, neu_out): # Square of difference
    return np.mean(np.abs(expected - neu_out)**2)

def error(actual, predicted): #sMAPE
    return np.mean(200 * np.abs(actual - predicted) / (np.abs(actual) + np.abs(predicted) + 0.00000001))


def make_batches(df, rand, batch_size=32):

    X = []
    Y = []
    T = []

    for i in range(len(df) - WINDOW + 1):
        window = df.iloc[i : i + WINDOW]

        if window[FEATURES].isna().to_numpy().any():
            continue

        x, target = load_data(df, i)

        X.append(x)
        Y.append(target)

        # Time of the 24 hours we predict
        T.append(
            df.iloc[i + WEEK : i + WINDOW]["datetime"].to_numpy()
        )

    X = np.asarray(X, dtype=np.float32)
    Y = np.asarray(Y, dtype=np.float32)
    T = np.asarray(T)

    if rand:
        order = rng.permutation(len(X))
        X = X[order]
        Y = Y[order]
        T = T[order]

    batches = []

    for start in range(0, len(X), batch_size):
        batches.append((
            X[start : start + batch_size],
            Y[start : start + batch_size],
            T[start : start + batch_size]
        ))

    return batches


def learn(batches, val_batches): 
    global w_0, w_1, w_2, bias_0, bias_1, bias_2
    best_loss, best_epoch, best = np.inf, 0, None

    for epoch in range(1, 101): 
        rng.shuffle(batches)
        for batch in batches:
            neu_hidd0_batch, neu_hidd1_batch, neu_out_batch = answer(batch[0])
            update_parameters(batch[0], neu_hidd0_batch, neu_hidd1_batch, neu_out_batch, batch[1])


        val_loss = np.mean([MSE_func(b[1], answer(b[0])[2]) for b in val_batches])
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best = [p.copy() for p in (w_0, w_1, w_2, bias_0, bias_1, bias_2)]
        elif epoch - best_epoch >= 10:
            break

    w_0, w_1, w_2, bias_0, bias_1, bias_2 = best # Back to best epoch
    print(f"{'=' * 10}  END OF LEARNING PROCESS (best epoch: {best_epoch}) {'=' * 10}")


def test(batches, city): 
    global TARGET

    predicted_values = []
    actual_values = []
    time_values = []
    all_actual = [] 
    all_predicted = [] 

    for batch in batches: 
        _, _, neu_out_batch = answer(batch[0])

        actual = denormalize(batch[1], TARGET)
        predicted = denormalize(neu_out_batch, TARGET)

        all_actual.append(actual) 
        all_predicted.append(predicted) 

        # Take the first predicted hour from each window
        actual_values.extend(actual[:, 0])
        predicted_values.extend(predicted[:, 0])
        time_values.extend(batch[2][:, 0])

    all_actual = np.concatenate(all_actual)
    all_predicted = np.concatenate(all_predicted) 

    print(f"{'TEST':<17} | {'MAE':>7} | {'MSE':>7} | sMAPE") 
    print( 
        f"{city:<17} | "
        f"{MAE_func(all_actual, all_predicted):>7.2f} | "
        f"{MSE_func(all_actual, all_predicted):>7.2f} | "
        f"{error(all_actual, all_predicted):>5.2f}%"
    )

    # Convert to numpy arrays
    actual_values = np.array(actual_values)
    predicted_values = np.array(predicted_values)
    time_values = pd.to_datetime(time_values)

    
    # Plot
    plt.figure(figsize=(18, 8))

    plt.plot(
        time_values,
        actual_values,
        label="Actual"
    )

    plt.plot(
        time_values,
        predicted_values,
        label="Predicted"
    )

    plt.title(f"{city}: Actual vs Predicted PM2.5")
    plt.xlabel("Time")
    plt.ylabel("PM2.5")
    plt.legend()
    plt.grid(True)
    plt.xticks(rotation=45)

    plt.tight_layout()
    plt.savefig(f"results/AI_prediction_{city}.png", dpi=300)
    plt.show()

def main():
    global MIN, MAX 

    cities = (("Beijing", df_beijing), ("Madrid", df_madrid)) 
    data = {} 
    for city, df in cities: 
        data[city] = prepare(df) + (MIN, MAX) 

    for city, other in (("Beijing", "Madrid"), ("Madrid", "Beijing")): 
        df_train, df_val, df_test, MIN, MAX = data[city] 
        init_weights()

        print(f"{'=' * 10}  START OF LEARNING PROCESS ({city})  {'=' * 10}")
        learn(make_batches(df_train, True), make_batches(df_val, True))

        test(make_batches(df_test, False), city)

        print(f"{'=' * 10}  {city} MODEL ON {other.upper()} DATA  {'=' * 10}") 
        test(make_batches(data[other][2], False), f"{city}_on_{other}") 

if __name__ == "__main__":
    main()
import numpy as np
import pandas as pd



FEATURES = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3"]
TARGET = "PM2.5"
WINDOW = 192
WEEK = 168
ALFA = 0.7

df = pd.read_csv("Beijing_AirQuality_2013-2017.csv")

expected = np.zeros(24, dtype=np.float32)
delta_out = 0
e = 0


rng = np.random.default_rng()

w_0 = rng.random((32, 1008), dtype=np.float32)
w_1 = rng.random((32, 32), dtype=np.float32)
w_2 = rng.random((24, 32), dtype=np.float32)

neu_inp = np.zeros(1008, dtype=np.float32)
neu_hidd0 = np.zeros(32, dtype=np.float32)
neu_hidd1 = np.zeros(32, dtype=np.float32)
neu_out = np.zeros(24, dtype=np.float32)

bias_0 = np.zeros(32, dtype=np.float32)
bias_1 = np.zeros(32, dtype=np.float32)
bias_2 = np.zeros(24, dtype=np.float32)


def sigm(x):
    return 1 / (1 + np.exp(-x))

def delta(e, y):
    return e * y * (1 - y)

def scale(arr, FEATURE):
    return (arr - np.min(df[FEATURE])) / (np.max(df[FEATURE]) - np.min(df[FEATURE]))


def load_data():

    global neu_inp, expected
    
    i = np.random.randint(0, len(df) - WINDOW + 1)
    while df[i:WINDOW+i][FEATURES].isna().to_numpy().any(): # find window without empty cells
        i = np.random.randint(0, len(df) - WINDOW + 1)


    df_7d = df[i:WEEK+i][FEATURES].copy() # make table of 168 hours with FEATURES
    expected = scale(df[WEEK+i:WEEK+i+24][TARGET], TARGET).to_numpy(dtype=np.float32) # table values of 24 predicted PM2.5 

    for FEATURE in FEATURES:
        df_7d[FEATURE] = scale(df_7d[FEATURE], FEATURE) # scale every value of table

    neu_inp = df_7d.to_numpy(dtype=np.float32).reshape(1008) # make the input values

def answer(): # calculate next 24h's PM2.5

    global neu_inp, neu_hidd0, neu_hidd1, neu_out

    neu_hidd0 = sigm(w_0 @ neu_inp + bias_0)
    neu_hidd1 = sigm(w_1 @ neu_hidd0 + bias_1)
    neu_out = sigm(w_2 @ neu_hidd1 + bias_2)




    
    


    

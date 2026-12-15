# PM2.5 Forecasting: Neural Network from Scratch vs. Linear Regression

Final project for CSPC. The goal is to predict the **next 24 hours of PM2.5** from the **previous 24 hours** of air-quality measurements, and to see how well a model trained in one city works in another.

Two approaches are compared on the same data and the same train/test split:

| File | Model |
|---|---|
| `main.py` | Fully connected neural network written **from scratch in NumPy** (manual forward pass, backpropagation and Adam optimizer) |
| `linear_regression.py` | Baseline: `sklearn.linear_model.LinearRegression` |

## Data

| Dataset | File | Period | Rows | Mean PM2.5 |
|---|---|---|---|---|
| Beijing (station Aotizhongxin) | `Beijing_AirQuality_2013-2017.csv` | 2013-03-01 – 2017-02-28 | 35 064 hourly | ~83 |
| Madrid | `Madrid_AirQuality_2013-2017.csv` | 2013-01-01 – 2017-12-31 | 43 824 hourly | ~10 |

Both files contain a `datetime` column and the pollutants `PM2.5`, `PM10`, `SO2`, `NO2`, `CO`, `O3`. Only these six columns are used. Madrid has many extra columns, which are ignored.

Pollution levels differ a lot between the two cities (Beijing is roughly 8 times higher on average). This matters for the cross-city tests below.

Sources: 
https://www.kaggle.com/datasets/sid321axn/beijing-multisite-airquality-data-set
https://datos.madrid.es/dataset/201200-0-calidad-aire-horario

## Method

**Preprocessing (same for both models)**

1. Missing values are filled by linear interpolation (gaps of up to 6 hours).
2. `log1p` is applied to all pollutants to reduce the effect of extreme peaks.
3. The hour of the day is added as two cyclic features, `hour_sin` and `hour_cos`.
4. The data is split **chronologically**: first 80% for training, last 20% for testing. The neural network additionally takes the last 10% of the training part as validation data for early stopping (72% train / 8% validation / 20% test).
5. A sample is a sliding window of 48 hours: the first 24 hours (8 features each, so 192 inputs) are the input and the next 24 hours of PM2.5 are the target (24 outputs). Windows that still contain missing values are skipped.

**Neural network (`main.py`)**

- Architecture: 192 → 32 → 32 → 24, sigmoid activation on every layer
- Min–max normalization with values taken from the training part only
- Backpropagation and the Adam optimizer implemented manually
- Mini-batches of 32, up to 100 epochs, early stopping after 10 epochs without improvement on validation data (the best weights are restored)

**Linear regression (`linear_regression.py`)**

- One multi-output `LinearRegression` that predicts all 24 hours at once
- No normalization needed

**Experiment**

For each city, a model is trained on that city and then tested twice:

1. on the test part of the **same city**
2. on the test part of the **other city** (the model has never seen it)

Metrics are computed in real PM2.5 units (after `expm1`) over all 24 predicted hours: **MAE**, **MSE** and **sMAPE** (and **R²** for linear regression).

## Results

Results of one run (the neural network starts from random weights, so its numbers change slightly between runs).

| Test | NN MAE | NN MSE | NN sMAPE | LR MAE | LR MSE | LR R² | LR sMAPE |
|---|---|---|---|---|---|---|---|
| Beijing → Beijing | 42.11 | 4868.65 | 59.16% | 42.55 | 4995.44 | 0.296 | 59.06% |
| Beijing → Madrid | 12.35 | 241.99 | 76.97% | 12.75 | 248.47 | −5.257 | 77.48% |
| Madrid → Madrid | 3.21 | 21.05 | 33.73% | 3.27 | 22.64 | 0.430 | 34.33% |
| Madrid → Beijing | 62.70 | 9881.46 | 95.65% | 47.21 | 5915.90 | 0.166 | 69.61% |

(NN = neural network, LR = linear regression, "A → B" = trained on A, tested on B.)

Plots of the first predicted hour against the actual value are saved as `results/AI_prediction_<test>.png` (neural network) and `results/LR_prediction_<test>.png` (linear regression).

![Beijing, neural network](results/AI_prediction_Beijing.png)
![Beijing, linear regression](results/LR_prediction_Beijing.png)

### Observations

- **Inside one city, both models are almost equal.** The neural network is only slightly better (for example MAE 42.11 vs 42.55 for Beijing). With a 24-hour history, PM2.5 depends mostly on a roughly linear relationship with its recent values, so the extra complexity of the network gives little.
- **Transfer between cities is poor.** Errors grow in both directions. A model trained on Beijing (high PM2.5) overestimates Madrid, which is why linear regression gets a negative R² there. A model trained on Madrid cannot reproduce the high Beijing peaks.
- **The neural network transfers worse than linear regression from Madrid to Beijing** (MAE 62.70 vs 47.21). The sigmoid output is scaled with the Madrid min–max range, so it cannot predict values far above anything it saw in training.
- The neural network is much slower: about 3.5 minutes on CPU versus about 6 seconds for linear regression.

## Project structure

```
.
├── main.py                           # neural network from scratch (NumPy)
├── linear_regression.py              # linear regression baseline (scikit-learn)
├── datatset                          # datasets
├── results                           # plots, neural network, linear regression
├── environment.yml                   # conda environment
└── LICENSE
```

## How to run

```bash
conda env create -f environment.yml
conda activate final_project

python main.py                # neural network, about 3-4 minutes
python linear_regression.py   # linear regression, a few seconds
```

Run the scripts from the project root, because the CSV files are loaded by relative path. Each script prints one line of mean errors per test and saves the plots as PNG files. `main.py` also opens the plots in windows (`plt.show()`), so close each window to continue.

## License

MIT, see [LICENSE](LICENSE).
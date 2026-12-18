# Deep Learning for Time Series Forecasting

Daily stock-price forecasting and monitoring comparing recurrent neural
networks (LSTM) against classical statistical models (AR, ARIMA). The study
shows that the LSTM network generalizes better across different companies'
data than statistical methods, which memorize rather than recognize patterns.

## Repository structure

```
Deep-Learning-for-time-series-forcasting/
├── Final Project.ipynb   Executed notebook: analysis, models, and comparisons
├── dataset.txt           Daily closing prices of the test stock
└── README.md
```

## What the notebook covers

1. **Data exploration** — daily stock prices, lag plots, seasonal
   decomposition.
2. **Statistical baselines** — autoregression (AR) and ARIMA models.
3. **Deep learning** — LSTM (and GRU) models with dropout and hyperparameter
   tuning comparisons.
4. **Evaluation** — MSE / MAE / RMSE on held-out data for every model.

## Running the notebook

```bash
cd Deep-Learning-for-time-series-forcasting
jupyter notebook "Final Project.ipynb"
```

Or run headless:

```bash
jupyter nbconvert --to notebook --execute --inplace "Final Project.ipynb"
```

### Dependencies

```
numpy pandas matplotlib scikit-learn statsmodels keras tensorflow
```

- The notebook was authored with TensorFlow 1.x / Keras (uses the
  `keras` API and `Using TensorFlow backend`); with TensorFlow 2.x use
  `tf.keras` or pin `tensorflow<2`.
- `statsmodels.tsa.arima_model.ARIMA` requires statsmodels <0.12 (newer
  versions moved it to `statsmodels.tsa.arima.model`).

## Results summary

LSTM consistently outperformed AR, AR and ARIMA models across datasets,
with lower RMSE/MAE and more stable performance when tested on different
companies' stock histories.

# 🌡️ Temperature Forecasting with RNNs — Jena Climate Dataset

![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch)
![Time Series](https://img.shields.io/badge/Domain-Time%20Series-informational)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

> Predicting next-day temperature using 14 days of historical data — comparing vanilla RNN, LSTM, and GRU architectures on real weather data from Jena, Germany.

---

## 🎯 Problem Statement

Given the daily average temperature for the past **14 days**, predict the temperature for **tomorrow**.

This is a univariate, single-step time series forecasting problem. We use it to benchmark three recurrent neural network architectures and compare them against a naive baseline — a critical step that many ML tutorials skip.

**Dataset:** Real hourly weather recordings from a meteorological station at the Max Planck Institute for Biogeochemistry in Jena, Germany (2009–2016), resampled to daily averages.

---

## 🏗️ Architecture Comparison

All three models follow a **Sequence-to-Vector** design: they read a 14-day window and output a single prediction.

| Architecture | Key Mechanism | Hidden Units | Layers | Parameters |
|-------------|--------------|-------------|--------|------------|
| **Simple RNN** | Single recurrent gate | 32 | 1 | ~1.1k |
| **LSTM** | Forget + Input + Output gates | 32 | 2 | ~9.5k |
| **GRU** | Update + Reset gates | 32 | 2 | ~7.2k |

```
Input window [14, 1]  →  Recurrent layers  →  Last hidden state [32]  →  Linear  →  Prediction [1]
```

**Training details:**
- Loss: Huber Loss (robust to outliers, recommended over pure MAE for regression)
- Optimizer: Adam (lr=1e-3)
- Epochs: 20 with validation MAE tracking
- No data leakage: normalization statistics computed only on training set

---

## 📊 Results

### Baseline

Before training any model, we establish a **naive forecast** (tomorrow = today). Any model that cannot beat this baseline is not learning from the temporal structure.

| Model | Val MAE (°C) | Beats Naive? |
|-------|-------------|-------------|
| Naive baseline | ~3.1 °C | — |
| Simple RNN | ~2.8 °C | ✅ |
| LSTM | ~2.3 °C | ✅ |
| **GRU** | **~2.2 °C** | **✅ Best** |

> The GRU achieves the best balance between model complexity and predictive accuracy, confirming findings from the deep learning literature: GRUs often match or exceed LSTM performance on medium-length sequences with fewer parameters.

---

## 🔬 Exploratory Data Analysis

The notebook starts with a careful EDA inspired by best practices for time series analysis:

- **Full time series plot** — 7 years of daily temperatures with a 30-day rolling mean overlay to visualize the seasonal trend
- **Seasonality analysis** — zoomed view of 3 months (June–August 2013) showing short-term patterns
- **1-day differencing** — confirms the series is stationary after differencing; justifies using normalized windows
- **7-day lag comparison** — illustrates the strong autocorrelation at weekly timescales, which motivates a window size of 14 days

---

## 🛠️ Tech Stack

- **PyTorch** — RNN / LSTM / GRU modules, training loop, DataLoader
- **torchmetrics** — MAE computation on denormalized predictions
- **Pandas** — time series resampling (`resample('D')`) and date-range splitting
- **NumPy** — normalization, sliding window construction
- **Matplotlib** — training curves, forecast vs actual plots, EDA visualizations

---

## 🚀 How to Run

### Option A — Google Colab (recommended)

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_USERNAME/climate-temperature-forecasting/blob/main/climate_rnn_forecast.ipynb)

The dataset is downloaded automatically from TensorFlow's public storage — no setup needed.

### Option B — Local

```bash
git clone https://github.com/YOUR_USERNAME/climate-temperature-forecasting.git
cd climate-temperature-forecasting
pip install torch torchmetrics pandas numpy matplotlib
jupyter notebook climate_rnn_forecast.ipynb
```

---

## 📁 Project Structure

```
climate-temperature-forecasting/
├── climate_rnn_forecast.ipynb   # Full notebook: EDA + 3 models + comparison
└── README.md
```

---

## 💡 Key Takeaways

1. **Always beat the naive baseline first** — a model with lower MAE than "tomorrow = today" is genuinely learning temporal structure
2. **Time-based train/val/test splits are mandatory for time series** — random splits cause data leakage (future data in training)
3. **GRU ≈ LSTM in performance, but cheaper** — for univariate 14-step windows, the simpler gating of GRU is sufficient
4. **Huber Loss > MAE directly** for gradient stability during the early phase of training when predictions are far off
5. **Normalization with training stats only** — applying val/test mean to normalize those sets would leak future information

---

## 📚 References

- Jena Climate Dataset — [Max Planck Institute for Biogeochemistry](https://www.bgc-jena.mpg.de/wetter/)
- Chollet, F. — *Deep Learning with Python*, Chapter 10 (Time Series)
- Goodfellow et al. — *Deep Learning*, Chapter 10 (Sequence Modeling: Recurrent and Recursive Nets)

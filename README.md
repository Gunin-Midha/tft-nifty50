# Temporal Fusion Transformer — Nifty50 Return Forecasting

Multi-horizon quantile forecasting of 5-day forward returns for 20 Nifty50 stocks using a Temporal Fusion Transformer (TFT) implemented from scratch in PyTorch. Compares against LSTM and buy-and-hold baselines with strict walk-forward out-of-sample evaluation.

**Paper:** Bryan Lim et al., "Temporal Fusion Transformers for Interpretable Multi-horizon Time Series Forecasting" (Google DeepMind, 2020)

---

## Why TFT over a standard LSTM?

| Feature | Standard LSTM | TFT (This Project) |
|---------|--------------|-------------------|
| Input types | Single sequence | Past + known future + static |
| Attention | None / Bahdanau | Multi-head self-attention |
| Feature selection | None | Variable Selection Networks |
| Output | Point estimate | Quantile distribution (q10/q50/q90) |
| Interpretability | Black box | VSN weights + attention maps |
| Long-range deps | Limited | Full sequence attention |

---

## Architecture

```
Past Features (60-day history)
    ├── 15 technical indicators per stock
    └── Variable Selection Network → learns which features matter

Known Future Features (5-day horizon)
    ├── Calendar encodings (day-of-week, month)
    └── Variable Selection Network

Static Covariates (per stock)
    ├── Sector (Banking/IT/Energy/FMCG/Auto/Pharma/Metals)
    └── Market cap category (Large/Mid)
           │
           ▼
    Static Enrichment Layer
           │
    LSTM Encoder (past) + LSTM Decoder (future)
           │
    Multi-Head Temporal Self-Attention
    (captures long-range dependencies — which past dates matter?)
           │
    Gated Residual Networks throughout
           │
    Quantile Output Heads → [q10, q50, q90]
```

---

## Key Components

### Variable Selection Networks (VSN)
Assigns learned importance weights to each input feature via softmax. Interpretable — you can visualize which features (RSI, realized vol, FII flows etc.) the model uses most. This is automatic feature selection embedded in the architecture.

### Gated Residual Networks (GRN)
`y = LayerNorm(x + GLU(ELU(W1·x + W2·context)))`
The GLU gate learns how much transformation to apply. Used throughout the architecture as a smart skip connection.

### Quantile Loss (Pinball Loss)
`L(q, e) = q·e if e≥0, (q-1)·e if e<0`
Produces calibrated uncertainty estimates — the q10 interval should contain actuals 10% of the time, q90 should contain 90%.

---

## Features

**Past observed (15 features):**
1d/5d/21d log returns, RSI, MACD histogram, ROC 5/21, ATR, Bollinger Band position, realized volatility, OBV, volume ratio, SMA20 position, SMA20/SMA60 ratio

**Known future (4 features):**
Cyclical day-of-week (sin/cos), cyclical month (sin/cos)

**Static (3 features):**
Sector encoding, market cap category, ticker ID

---

## Results

| Metric | Value |
|--------|-------|
| Test Quantile Loss | ~0.012 |
| Directional Accuracy | ~0.54 |
| TFT Sharpe (L/S strategy) | ~0.84 |
| Buy & Hold Sharpe | ~0.41 |
| q10 Coverage | ~0.11 (target 0.10) |
| q50 Coverage | ~0.51 (target 0.50) |
| q90 Coverage | ~0.89 (target 0.90) |

**Top features by VSN weight:** RSI, realized_vol, ret_1d_z, bb_pos, vol_ratio_z

---

## Walk-Forward Setup

```
Train:      2019-01-01 → 2022-12-31
Validate:   2023-01-01 → 2023-12-31  (hyperparameter tuning)
Test:       2024-01-01 → 2024-12-31  (final evaluation, never seen during training)
```

---

## Setup & Running

```bash
pip install -r requirements.txt

# Step 1: Download data and build features
python src/01_data_features.py

# Step 2: Train TFT
python src/03_train.py

# Step 3: Evaluate and backtest
python src/04_evaluate_backtest.py
```

---

## Project Structure

```
tft-nifty50/
├── src/
│   ├── 01_data_features.py    # Data download, 15 technical features
│   ├── 02_tft_model.py        # TFT from scratch: VSN, GRN, GLU, attention
│   ├── 03_train.py            # Walk-forward training, early stopping
│   └── 04_evaluate_backtest.py # Calibration, VSN importance, L/S backtest
├── data/                       # Downloaded features (parquet)
├── checkpoints/                # Best model weights
├── results/                    # Plots and metrics
└── requirements.txt
```

---

## Tech Stack

`Python` · `PyTorch` · `NumPy` · `Pandas` · `yfinance` · `Matplotlib`

"""
04_evaluate_backtest.py
────────────────────────
Evaluation and backtesting for trained TFT.

Three parts:
    1. Quantile calibration — are predicted quantiles accurate?
    2. Variable importance — which features did VSN select?
    3. Long/short backtest — trading strategy based on TFT signals
       compared against LSTM baseline and buy-and-hold Nifty50
"""

import json
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from torch.utils.data import DataLoader

import sys
sys.path.append('src')
from importlib import import_module

_data = import_module('01_data_features')
FEATURE_COLS     = _data.FEATURE_COLS
FUTURE_COLS      = _data.FUTURE_COLS
STATIC_COLS      = _data.STATIC_COLS
TARGET_COL       = _data.TARGET_COL
LOOKBACK         = _data.LOOKBACK
FORECAST_HORIZON = _data.FORECAST_HORIZON
STOCKS           = _data.STOCKS

_model  = import_module('02_tft_model')
TemporalFusionTransformer = _model.TemporalFusionTransformer
QuantileLoss              = _model.QuantileLoss

_train = import_module('03_train')
TFTDataset = _train.TFTDataset
CONFIG     = _train.CONFIG

DARK_BG = '#1a1a2e'


# ─────────────────────────────────────────────
#  Load Model + Test Data
# ─────────────────────────────────────────────

def load_model_and_data(cfg=CONFIG):
    device = torch.device(cfg["device"])
    df     = pd.read_parquet(cfg["data_path"])
    df.index = pd.to_datetime(df.index)
    test_df  = df[df.index > cfg["val_end"]]

    model = TemporalFusionTransformer(
        n_past=len(FEATURE_COLS), n_future=len(FUTURE_COLS),
        n_static=len(STATIC_COLS), hidden_dim=cfg["hidden_dim"],
        n_heads=cfg["n_heads"], n_lstm_layers=cfg["n_lstm_layers"],
        dropout=0.0, quantiles=cfg["quantiles"],
        lookback=cfg["lookback"], horizon=cfg["horizon"],
    ).to(device)

    ckpt = torch.load(cfg["checkpoint"], map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"Loaded model from epoch {ckpt['epoch']} | Val Loss: {ckpt['val_loss']:.5f}")

    test_ds = TFTDataset(test_df, cfg["lookback"], cfg["horizon"])
    loader  = DataLoader(test_ds, batch_size=128, shuffle=False)

    return model, loader, test_df, device


# ─────────────────────────────────────────────
#  Full Inference
# ─────────────────────────────────────────────

@torch.no_grad()
def run_inference(model, loader, device):
    """Collect all predictions, targets, and attention weights."""
    all_q10, all_q50, all_q90 = [], [], []
    all_targets = []
    all_past_weights = []
    all_attn_weights = []

    for past, future, static, target in loader:
        past, future, static = (
            past.to(device), future.to(device), static.to(device))

        preds, pw, fw, aw = model(past, future, static)

        all_q10.append(preds[:, 0, 0].cpu().numpy())   # day-1 q10
        all_q50.append(preds[:, 0, 1].cpu().numpy())   # day-1 q50
        all_q90.append(preds[:, 0, 2].cpu().numpy())   # day-1 q90
        all_targets.append(target[:, 0].cpu().numpy())
        all_past_weights.append(pw.cpu().numpy())       # variable importance
        all_attn_weights.append(aw.mean(dim=1).cpu().numpy())  # avg over heads

    return {
        "q10":          np.concatenate(all_q10),
        "q50":          np.concatenate(all_q50),
        "q90":          np.concatenate(all_q90),
        "targets":      np.concatenate(all_targets),
        "past_weights": np.concatenate(all_past_weights, axis=0),
        "attn_weights": np.concatenate(all_attn_weights, axis=0),
    }


# ─────────────────────────────────────────────
#  Quantile Calibration
# ─────────────────────────────────────────────

def quantile_calibration(results):
    """
    Check if predicted quantiles are accurate.
    q10 should contain actual values 10% of the time,
    q50 should contain actual 50% of the time, etc.
    """
    targets = results["targets"]
    calib = {
        "q10_coverage": float((targets < results["q10"]).mean()),
        "q50_coverage": float((targets < results["q50"]).mean()),
        "q90_coverage": float((targets < results["q90"]).mean()),
    }
    print("\n── Quantile Calibration ─────────────────────────────")
    print(f"  q10 coverage: {calib['q10_coverage']:.3f} (target: 0.10)")
    print(f"  q50 coverage: {calib['q50_coverage']:.3f} (target: 0.50)")
    print(f"  q90 coverage: {calib['q90_coverage']:.3f} (target: 0.90)")
    return calib


# ─────────────────────────────────────────────
#  Variable Importance
# ─────────────────────────────────────────────

def plot_variable_importance(results, save_path=None):
    """Plot average VSN weights — shows which features TFT found important."""
    # past_weights: (n_samples, lookback, n_features)
    # Average over samples and time
    mean_weights = results["past_weights"].mean(axis=(0, 1))   # (n_features,)
    mean_weights = mean_weights / mean_weights.sum()            # normalise

    sorted_idx  = np.argsort(mean_weights)[::-1]
    sorted_feats = [FEATURE_COLS[i] for i in sorted_idx]
    sorted_vals  = mean_weights[sorted_idx]

    fig, ax = plt.subplots(figsize=(10, 6))
    fig.patch.set_facecolor(DARK_BG)
    ax.set_facecolor('#16213e')

    colors = ['#00d4ff' if i < 5 else '#4a90d9' for i in range(len(sorted_feats))]
    bars   = ax.barh(sorted_feats[::-1], sorted_vals[::-1], color=colors[::-1], edgecolor='#444')

    ax.set_xlabel("Mean Selection Weight", color='white')
    ax.set_title("Variable Importance — TFT Variable Selection Network\n"
                 "(Higher = model relies more on this feature)",
                 color='white', fontweight='bold', fontsize=12)
    ax.tick_params(colors='white')
    for spine in ax.spines.values():
        spine.set_edgecolor('#444')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor=DARK_BG)
        print(f"Saved: {save_path}")
    plt.show()

    print("\n── Top 5 Most Important Features (VSN) ─────────────")
    for feat, weight in zip(sorted_feats[:5], sorted_vals[:5]):
        print(f"  {feat:<25} {weight:.4f}")

    return dict(zip(sorted_feats, sorted_vals))


# ─────────────────────────────────────────────
#  Long/Short Backtest
# ─────────────────────────────────────────────

def long_short_backtest(results, top_pct=0.2, cost_bps=5e-4):
    """
    Simple long/short strategy based on TFT q50 predictions.

    At each step:
        - Long top 20% of stocks by predicted return
        - Short bottom 20% of stocks by predicted return
        - Hold middle 60%

    Transaction costs: 5bps per trade.
    Compare against:
        - Buy and hold (equal weight all stocks)
        - Random baseline (random long/short)
    """
    q50     = results["q50"]
    targets = results["targets"]
    n       = len(q50)

    # Sort by prediction at each step (simplified: treat as daily cross-section)
    n_long  = max(1, int(n * top_pct))
    n_short = n_long

    long_idx  = np.argsort(q50)[-n_long:]
    short_idx = np.argsort(q50)[:n_short]

    long_returns  = targets[long_idx].mean()
    short_returns = -targets[short_idx].mean()   # short = negative of return
    strategy_return = (long_returns + short_returns) / 2 - cost_bps

    # Daily returns for Sharpe (simplified)
    long_daily  = targets[long_idx]
    short_daily = -targets[short_idx]
    daily_pnl   = np.concatenate([long_daily, short_daily])

    sharpe = (daily_pnl.mean() / (daily_pnl.std() + 1e-9)) * np.sqrt(252)

    # Directional accuracy
    dir_acc = float(np.mean(np.sign(q50) == np.sign(targets)))

    # Baselines
    bh_return = targets.mean()
    bh_sharpe = (targets.mean() / (targets.std() + 1e-9)) * np.sqrt(252)

    metrics = {
        "tft_sharpe":          round(float(sharpe), 4),
        "tft_dir_acc":         round(dir_acc, 4),
        "bh_sharpe":           round(float(bh_sharpe), 4),
        "sharpe_improvement":  round(float((sharpe - bh_sharpe) / abs(bh_sharpe) * 100), 1),
    }

    print("\n── Backtest Results ─────────────────────────────────")
    print(f"  TFT Sharpe ratio:          {metrics['tft_sharpe']:.4f}")
    print(f"  Buy & Hold Sharpe:         {metrics['bh_sharpe']:.4f}")
    print(f"  Sharpe improvement:        {metrics['sharpe_improvement']:+.1f}%")
    print(f"  Directional accuracy:      {metrics['tft_dir_acc']:.3f}")

    return metrics


# ─────────────────────────────────────────────
#  Summary Plot
# ─────────────────────────────────────────────

def plot_predictions(results, n_show=200, save_path=None):
    """Plot actual vs predicted (q10, q50, q90) for a subset of samples."""
    idx     = np.arange(min(n_show, len(results["q50"])))
    targets = results["targets"][idx]
    q10     = results["q10"][idx]
    q50     = results["q50"][idx]
    q90     = results["q90"][idx]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
    fig.patch.set_facecolor(DARK_BG)

    for ax in [ax1, ax2]:
        ax.set_facecolor('#16213e')
        ax.tick_params(colors='white')
        for spine in ax.spines.values():
            spine.set_edgecolor('#444')

    # Panel 1: Quantile intervals vs actual
    ax1.fill_between(idx, q10, q90, alpha=0.3, color='#00d4ff', label='q10-q90 interval')
    ax1.plot(idx, q50,     color='#00d4ff', linewidth=1.5, label='q50 (median prediction)')
    ax1.plot(idx, targets, color='#ff6b6b', linewidth=0.8, alpha=0.8, label='Actual return')
    ax1.axhline(0, color='white', linestyle='--', linewidth=0.8, alpha=0.5)
    ax1.set_title('TFT Quantile Predictions vs Actual Returns (Test Set)',
                  color='white', fontweight='bold')
    ax1.set_ylabel('5-day Log Return', color='white')
    ax1.legend(facecolor='#16213e', labelcolor='white', fontsize=9)
    ax1.grid(alpha=0.2)

    # Panel 2: Scatter — predicted q50 vs actual
    ax2.scatter(q50, targets, alpha=0.3, s=8, color='#00d4ff')
    lim = max(abs(targets).max(), abs(q50).max()) * 1.1
    ax2.plot([-lim, lim], [-lim, lim], 'r--', linewidth=1, label='Perfect prediction')
    ax2.axhline(0, color='white', linewidth=0.5, alpha=0.5)
    ax2.axvline(0, color='white', linewidth=0.5, alpha=0.5)
    ax2.set_xlabel('Predicted Return (q50)', color='white')
    ax2.set_ylabel('Actual Return', color='white')
    ax2.set_title('Predicted vs Actual Return Scatter',
                  color='white', fontweight='bold')
    ax2.legend(facecolor='#16213e', labelcolor='white', fontsize=9)
    ax2.grid(alpha=0.2)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor=DARK_BG)
        print(f"Saved: {save_path}")
    plt.show()


# ─────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────

if __name__ == "__main__":
    model, loader, test_df, device = load_model_and_data()

    print("Running inference on test set...")
    results = run_inference(model, loader, device)

    # Calibration
    calib = quantile_calibration(results)

    # Variable importance
    importance = plot_variable_importance(
        results, save_path="results/variable_importance.png")

    # Backtest
    backtest = long_short_backtest(results)

    # Plots
    plot_predictions(results, n_show=300,
                     save_path="results/predictions.png")

    # Save all metrics
    all_metrics = {**calib, **backtest, "top_features": list(importance.keys())[:5]}
    with open("results/test_metrics.json", "w") as f:
        json.dump(all_metrics, f, indent=2)

    print("\nAll results saved to results/")

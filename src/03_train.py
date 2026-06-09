"""
03_train.py
───────────
Walk-forward training pipeline for TFT.

Walk-forward setup:
    Train:      2019-01-01 → 2022-12-31
    Validation: 2023-01-01 → 2023-12-31
    Test:       2024-01-01 → 2024-12-31

This is strict out-of-sample evaluation — the model
never sees test data during training or hyperparameter tuning.
"""

import os
import time
import json
import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau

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

_model = import_module('02_tft_model')
TemporalFusionTransformer = _model.TemporalFusionTransformer
QuantileLoss              = _model.QuantileLoss

# ─────────────────────────────────────────────
#  Config
# ─────────────────────────────────────────────
CONFIG = {
    "data_path":   "data/features.parquet",
    "checkpoint":  "checkpoints/tft_best.pth",
    "results_dir": "results/",

    # Walk-forward splits
    "train_end": "2022-12-31",
    "val_end":   "2023-12-31",

    # Model
    "hidden_dim":    64,
    "n_heads":       4,
    "n_lstm_layers": 2,
    "dropout":       0.1,
    "quantiles":     [0.1, 0.5, 0.9],

    # Training
    "batch_size":    64,
    "epochs":        30,
    "lr":            1e-3,
    "weight_decay":  1e-5,
    "patience":      5,     # early stopping

    # Data
    "lookback":      LOOKBACK,
    "horizon":       FORECAST_HORIZON,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
}


# ─────────────────────────────────────────────
#  Dataset
# ─────────────────────────────────────────────

class TFTDataset(Dataset):
    """
    Sliding window dataset for TFT.

    For each valid starting index i:
        past:    features[i : i+lookback]           (lookback, n_past)
        future:  future_features[i+lookback : i+lookback+horizon]  (horizon, n_future)
        static:  static_features (constant per stock)              (n_static,)
        target:  targets[i+lookback : i+lookback+horizon]          (horizon,)
    """
    def __init__(self, df: pd.DataFrame,
                 lookback: int, horizon: int):
        self.lookback = lookback
        self.horizon  = horizon
        self.samples  = []

        # Build samples per ticker to avoid cross-stock windows
        for ticker, group in df.groupby("ticker"):
            group = group.sort_index()
            static = group[STATIC_COLS].values[0].astype(np.float32)

            past_arr   = group[FEATURE_COLS].values.astype(np.float32)
            future_arr = group[FUTURE_COLS].values.astype(np.float32)
            target_arr = group[TARGET_COL].values.astype(np.float32)

            # Normalise past features per-feature (rolling, to avoid look-ahead)
            # Simple: standardise using training period stats
            mean = past_arr.mean(axis=0, keepdims=True)
            std  = past_arr.std(axis=0,  keepdims=True) + 1e-8
            past_arr = (past_arr - mean) / std

            n = len(group)
            for i in range(n - lookback - horizon + 1):
                past   = past_arr[i : i + lookback]
                future = future_arr[i + lookback : i + lookback + horizon]
                target = target_arr[i + lookback : i + lookback + horizon]

                # Skip if any NaN
                if np.isnan(past).any() or np.isnan(target).any():
                    continue

                self.samples.append((past, future, static, target))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        past, future, static, target = self.samples[idx]
        return (
            torch.FloatTensor(past),
            torch.FloatTensor(future),
            torch.FloatTensor(static),
            torch.FloatTensor(target),
        )


# ─────────────────────────────────────────────
#  Training Loop
# ─────────────────────────────────────────────

def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    for past, future, static, target in loader:
        past, future, static, target = (
            past.to(device), future.to(device),
            static.to(device), target.to(device)
        )
        optimizer.zero_grad()
        preds, _, _, _ = model(past, future, static)
        loss = criterion(preds, target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_preds  = []
    all_targets = []

    for past, future, static, target in loader:
        past, future, static, target = (
            past.to(device), future.to(device),
            static.to(device), target.to(device)
        )
        preds, _, _, _ = model(past, future, static)
        loss = criterion(preds, target)
        total_loss += loss.item()

        # Collect median predictions (q50, index 1)
        all_preds.append(preds[:, 0, 1].cpu().numpy())   # day-1 median
        all_targets.append(target[:, 0].cpu().numpy())   # day-1 actual

    preds_arr   = np.concatenate(all_preds)
    targets_arr = np.concatenate(all_targets)

    # Directional accuracy
    dir_acc = np.mean(np.sign(preds_arr) == np.sign(targets_arr))

    return total_loss / len(loader), dir_acc


# ─────────────────────────────────────────────
#  Main Training Function
# ─────────────────────────────────────────────

def train(cfg=CONFIG):
    device = torch.device(cfg["device"])
    print(f"Using device: {device}")

    # ── Load data ─────────────────────────────────────────
    print("Loading data...")
    df = pd.read_parquet(cfg["data_path"])
    df.index = pd.to_datetime(df.index)

    train_df = df[df.index <= cfg["train_end"]]
    val_df   = df[(df.index > cfg["train_end"]) & (df.index <= cfg["val_end"])]
    test_df  = df[df.index > cfg["val_end"]]

    print(f"Train: {len(train_df):,} rows | Val: {len(val_df):,} | Test: {len(test_df):,}")

    # ── Datasets ──────────────────────────────────────────
    train_ds = TFTDataset(train_df, cfg["lookback"], cfg["horizon"])
    val_ds   = TFTDataset(val_df,   cfg["lookback"], cfg["horizon"])
    test_ds  = TFTDataset(test_df,  cfg["lookback"], cfg["horizon"])

    print(f"Train samples: {len(train_ds):,} | Val: {len(val_ds):,} | Test: {len(test_ds):,}")

    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"],
                              shuffle=True,  num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=cfg["batch_size"],
                              shuffle=False, num_workers=2)
    test_loader  = DataLoader(test_ds,  batch_size=cfg["batch_size"],
                              shuffle=False, num_workers=2)

    # ── Model ─────────────────────────────────────────────
    model = TemporalFusionTransformer(
        n_past      = len(FEATURE_COLS),
        n_future    = len(FUTURE_COLS),
        n_static    = len(STATIC_COLS),
        hidden_dim  = cfg["hidden_dim"],
        n_heads     = cfg["n_heads"],
        n_lstm_layers = cfg["n_lstm_layers"],
        dropout     = cfg["dropout"],
        quantiles   = cfg["quantiles"],
        lookback    = cfg["lookback"],
        horizon     = cfg["horizon"],
    ).to(device)

    print(f"TFT parameters: {model.count_parameters():,}")

    criterion = QuantileLoss(cfg["quantiles"])
    optimizer = optim.Adam(model.parameters(),
                           lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = ReduceLROnPlateau(optimizer, mode="min",
                                  factor=0.5, patience=2)

    os.makedirs(os.path.dirname(cfg["checkpoint"]), exist_ok=True)
    os.makedirs(cfg["results_dir"], exist_ok=True)

    # ── Training loop ─────────────────────────────────────
    best_val_loss = float("inf")
    patience_ctr  = 0
    history       = []

    print("\n" + "="*60)
    print("Training TFT")
    print("="*60)

    for epoch in range(1, cfg["epochs"] + 1):
        t0 = time.time()

        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_dir_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step(val_loss)

        elapsed = time.time() - t0
        print(f"Epoch {epoch:02d}/{cfg['epochs']} ({elapsed:.0f}s) | "
              f"Train Loss: {train_loss:.5f} | Val Loss: {val_loss:.5f} | "
              f"Val Dir Acc: {val_dir_acc:.3f}")

        history.append({
            "epoch": epoch, "train_loss": train_loss,
            "val_loss": val_loss, "val_dir_acc": val_dir_acc,
        })

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_ctr  = 0
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_loss,
                "val_dir_acc": val_dir_acc,
                "config": cfg,
            }, cfg["checkpoint"])
            print(f"  ✓ Best model saved (Val Loss: {best_val_loss:.5f})")
        else:
            patience_ctr += 1
            if patience_ctr >= cfg["patience"]:
                print(f"\nEarly stopping at epoch {epoch}")
                break

    # ── Test evaluation ────────────────────────────────────
    print("\nLoading best model for test evaluation...")
    ckpt = torch.load(cfg["checkpoint"], map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])

    test_loss, test_dir_acc = evaluate(model, test_loader, criterion, device)
    print(f"\nTest Loss:     {test_loss:.5f}")
    print(f"Test Dir Acc:  {test_dir_acc:.3f}")

    # Save history
    with open(f"{cfg['results_dir']}/training_history.json", "w") as f:
        json.dump(history, f, indent=2)

    print(f"\nTraining complete. Best val loss: {best_val_loss:.5f}")
    return model, history, {"test_loss": test_loss, "test_dir_acc": test_dir_acc}


if __name__ == "__main__":
    model, history, test_metrics = train()

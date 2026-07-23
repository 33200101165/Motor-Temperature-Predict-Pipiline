"""
Test TNN TorchScript model on Leedrive ROM output data.
========================================================
- Loads data/models/tnn_jit_torch.pt
- Runs inference on data/input/Leedrive_test_ROM_output.csv
- Computes MSE & max absolute error for each target
- Generates comparison plots in plots/
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
import torch

# ==========================================
# Paths
# ==========================================
BASE = Path(__file__).resolve().parent
CSV_PATH = BASE / "data" / "input" / "Leedrive_test_ROM_output.csv"
MODEL_PATH = BASE / "data" / "models" / "tnn_jit_torch.pt"
PLOTS_DIR = BASE / "plots"
PLOTS_DIR.mkdir(exist_ok=True, parents=True)

# ==========================================
# Config — must match test_thermalnn.py
# ==========================================
TARGET_COLS = ["winding", "pm", "yoke", "tooth"]  # model output order
temperature_cols = TARGET_COLS + ["HWJ_inletTemp","Vent_inletTemp"]
TEMP_SCALE = 200.0

# Normalization divisors from training data (max_abs of non-temp cols)
NONTEMP_MAX_ABS = {
    "torque": 100.0,
    "speed": 8000.0,
    "HWJ_flowrate": 5.0,
    "Vent_flowrate": 7.5,
}

# ==========================================
# [1] Load & normalize test data
# ==========================================
print("=" * 60)
print("TNN Model Test on Leedrive ROM Output")
print("=" * 60)

df = pd.read_csv(CSV_PATH)
print(f"\nLoaded test data: {df.shape[0]} rows, columns: {list(df.columns)}")

# Drop time_s — not used by the model
if "time_s" in df.columns:
    df = df.drop(columns=["time_s"])

# Normalize temperatures
for col in temperature_cols:
    df[col] = df[col] / TEMP_SCALE

# Normalize non-temperature columns using training-data max_abs
for col, divisor in NONTEMP_MAX_ABS.items():
    if col in df.columns:
        df[col] = df[col] / divisor

# Determine input columns (everything except targets)
input_cols = [c for c in df.columns if c not in TARGET_COLS]
print(f"Input columns: {input_cols}")

# ==========================================
# [2] Build input tensor & initial hidden state
# ==========================================
# Shape: (T, 1, F) — single profile, batch_size=1
input_array = df[input_cols].values.astype(np.float32)  # (T, F)
input_tensor = torch.from_numpy(input_array).unsqueeze(1)  # (T, 1, F)

# Ground-truth targets in model order: winding, pm, yoke, tooth
y_true_norm = df[TARGET_COLS].values.astype(np.float32)  # (T, 4)

# Initial hidden state = first row's ground-truth temperatures
initial_hidden = torch.from_numpy(y_true_norm[0:1]).float()  # (1, 4)

print(f"Input tensor shape: {input_tensor.shape}")
print(f"Initial hidden shape: {initial_hidden.shape}")

# ==========================================
# [3] Load model & run inference
# ==========================================
print(f"\nLoading model from: {MODEL_PATH}")
model = torch.jit.load(str(MODEL_PATH))
model.eval()

with torch.no_grad():
    pred, _ = model(input_tensor, initial_hidden)
    pred = pred.squeeze(1).cpu().numpy()  # (T, 4)

# Denormalize predictions
y_pred = pred * TEMP_SCALE  # °C
y_true = y_true_norm * TEMP_SCALE  # °C

print(f"Predictions shape: {y_pred.shape}")

# ==========================================
# [4] Compute metrics
# ==========================================
print("\n" + "-" * 50)
print(f"{'Target':<12} {'MSE (K^2)':>12} {'Max|Err| (K)':>14} {'RMSE (K)':>12}")
print("-" * 50)

metrics = {}
for i, tgt in enumerate(TARGET_COLS):
    mse = ((y_pred[:, i] - y_true[:, i]) ** 2).mean()
    rmse = np.sqrt(mse)
    max_abs = np.abs(y_pred[:, i] - y_true[:, i]).max()
    metrics[tgt] = {"mse": mse, "rmse": rmse, "max_abs": max_abs}
    print(f"{tgt:<12} {mse:>12.3f} {max_abs:>14.3f} {rmse:>12.3f}")

avg_mse = np.mean([m["mse"] for m in metrics.values()])
avg_rmse = np.mean([m["rmse"] for m in metrics.values()])
avg_max_abs = np.mean([m["max_abs"] for m in metrics.values()])
print("-" * 50)
print(f"{'AVERAGE':<12} {avg_mse:>12.3f} {avg_max_abs:>14.3f} {avg_rmse:>12.3f}")

# ==========================================
# [5] Plot results
# ==========================================
print(f"\nGenerating plots -> {PLOTS_DIR}/")

TARGET_LABELS = {
    "winding": "Stator Winding Temp (°C)",
    "pm": "Permanent Magnet Temp (°C)",
    "yoke": "Stator Yoke Temp (°C)",
    "tooth": "Stator Tooth Temp (°C)",
}

# --- 5a. 4-panel comparison plot ---
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
for i, tgt in enumerate(TARGET_COLS):
    ax = axes[i // 2, i % 2]
    x = np.arange(len(y_true))
    ax.plot(x, y_true[:, i], "--", color="black", linewidth=1.5, alpha=0.7, label="Ground Truth")
    ax.plot(x, y_pred[:, i], "-", color="tab:blue", linewidth=1.0, label="TNN Prediction")
    m = metrics[tgt]
    ax.set_title(
        f"{tgt}  |  MSE={m['mse']:.2f} K^2  |  RMSE={m['rmse']:.2f} K  |  Max|Err|={m['max_abs']:.2f} K",
        fontsize=10,
        fontweight="bold",
    )
    ax.set_xlabel("Time step (5 s)")
    ax.set_ylabel(TARGET_LABELS[tgt])
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.tick_params(labelsize=8)

fig.suptitle(
    "TNN Model — Leedrive ROM Output Test",
    fontsize=14,
    fontweight="bold",
)
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(PLOTS_DIR / "leedrive_test_comparison.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("  [OK] leedrive_test_comparison.png")

# --- 5b. Error over time plot ---
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
for i, tgt in enumerate(TARGET_COLS):
    ax = axes[i // 2, i % 2]
    error = y_pred[:, i] - y_true[:, i]
    x = np.arange(len(error))
    ax.plot(x, error, "-", color="tab:red", linewidth=0.8, alpha=0.8)
    ax.axhline(y=0, color="black", linestyle="--", linewidth=0.8)
    ax.fill_between(x, error, 0, alpha=0.15, color="tab:red")
    ax.set_title(f"{tgt} — Prediction Error over Time", fontsize=10, fontweight="bold")
    ax.set_xlabel("Time step (5 s)")
    ax.set_ylabel("Error (K)")
    ax.grid(True, alpha=0.3)
    ax.tick_params(labelsize=8)

fig.suptitle(
    "TNN Model — Prediction Error (Predicted − True)",
    fontsize=14,
    fontweight="bold",
)
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(PLOTS_DIR / "leedrive_test_error.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("  [OK] leedrive_test_error.png")

# --- 5c. Error distribution histogram ---
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
for i, tgt in enumerate(TARGET_COLS):
    ax = axes[i // 2, i % 2]
    error = y_pred[:, i] - y_true[:, i]
    ax.hist(error, bins=60, edgecolor="black", alpha=0.7, color="tab:blue")
    ax.axvline(x=0, color="black", linestyle="--", linewidth=1)
    ax.set_xlabel("Prediction Error (K)")
    ax.set_ylabel("Frequency")
    ax.set_title(f"{tgt} — Error Distribution", fontsize=10, fontweight="bold")
    ax.grid(True, alpha=0.3)

fig.suptitle(
    "TNN Model — Error Distribution per Target",
    fontsize=14,
    fontweight="bold",
)
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig(PLOTS_DIR / "leedrive_test_error_distribution.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("  [OK] leedrive_test_error_distribution.png")

print("\nDone.")

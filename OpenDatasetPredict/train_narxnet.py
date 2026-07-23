"""
NARXNET MCU — Per-Target Nonlinear ARX Neural Networks
========================================================
- 4 targets: stator_winding, stator_tooth, stator_yoke, pm
- Model: Per-target NARXNET (single hidden layer FFNN each)
  Each target uses only its OWN AR lags → no cross-contamination
  Input: exogenous features + own AR lags (p=2)
  Hidden: 1 fully-connected layer with ReLU
  Output: 1 target temperature
- MCU constraint: stator temps measurable (thermistors), pm NOT
  → stator AR lags from real sensors, pm AR lag from prediction
- Training:
  Stator models: standard training (perfect AR lags always available)
  PM model: noise injection on AR lags + stronger L2 regularization
- Inference: autoregressive rollout, mixed real/predicted AR lags
- Output: direct vs recursive comparison plots

Reference: train_armax_mcu.py (same per-target architecture pattern)
"""

import sys, os
import numpy as np
import pandas as pd
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error

# ==========================================
# Config
# ==========================================
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
PLOTS_DIR = os.path.join(OUT_DIR, 'plots')
CSV_PATH = os.path.join(OUT_DIR, "measures_v2.csv")
TEMP_SCALE = 200.0
TEST_PROFILES = [60, 62, 74]

TARGETS = ['stator_winding', 'stator_tooth', 'stator_yoke', 'pm']
MEASURABLE_TEMPS = ['stator_winding', 'stator_tooth', 'stator_yoke']
UNMEASURABLE_TEMP = 'pm'
TEMPERATURE_COLS = TARGETS + ['ambient']

RAW_SENSORS = ['i_d', 'i_q', 'u_d', 'u_q', 'motor_speed', 'torque',
               'ambient', 'coolant']

# NARXNET hyperparameters
AR_ORDER = 2            # number of AR lags per target
HIDDEN_SIZE = 32        # single hidden layer neurons (per-target model)
BATCH_SIZE = 256
EPOCHS = 40
LR = 0.001
WEIGHT_DECAY = 1e-5     # L2 regularization for stator models
PM_WEIGHT_DECAY = 1e-2  # stronger L2 for PM (shrinks AR coefs → stability)
PM_AR_NOISE_STD = 0.05  # noise std for PM AR lags during training

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

os.makedirs(PLOTS_DIR, exist_ok=True)

print("=" * 60)
print("NARXNET MCU — Per-Target Single Hidden Layer FFNNs")
print("=" * 60)
print(f"Device: {DEVICE}")
print(f"Targets: {TARGETS}")
print(f"AR order: {AR_ORDER}")
print(f"Measurable (real AR lags): {MEASURABLE_TEMPS}")
print(f"Unmeasurable (predicted AR lag): {UNMEASURABLE_TEMP}")
print(f"Architecture per target: {15+AR_ORDER} → {HIDDEN_SIZE} → 1")
print(f"PM regularization: weight_decay={PM_WEIGHT_DECAY}, "
      f"AR noise std={PM_AR_NOISE_STD}")
print(f"Test profiles: {TEST_PROFILES}")

# ==========================================
# [1] Load + normalize (TNN scheme)
# ==========================================
print("\n[1/6] Load & Normalize (TNN scheme)")

df = pd.read_csv(CSV_PATH)
print(f"  Data: {df.shape[0]} rows, {df['profile_id'].nunique()} profiles")

for col in TEMPERATURE_COLS:
    df[col] = df[col] / TEMP_SCALE
non_temp = [c for c in df.columns if c not in TEMPERATURE_COLS + ['profile_id']]
for col in non_temp:
    mx = df[col].abs().max()
    if mx > 0:
        df[col] = df[col] / mx

# ==========================================
# [2] Train/test split (TNN-aligned)
# ==========================================
print("\n[2/6] Split (TNN-aligned)")

train_df = df[~df['profile_id'].isin(TEST_PROFILES)].copy()
test_df = df[df['profile_id'].isin(TEST_PROFILES)].copy()
print(f"  Train: {len(train_df)} ({train_df['profile_id'].nunique()} profiles)")
print(f"  Test:  {len(test_df)} ({len(TEST_PROFILES)} profiles)")

# ==========================================
# [3] Feature engineering
# ==========================================
print("\n[3/6] Feature Engineering")


def make_exog_features(df_in):
    """Exogenous features from raw sensors (MCU-computable)."""
    d = df_in.copy()
    d['i_sq_sum'] = d['i_d']**2 + d['i_q']**2
    d['i_magnitude'] = np.sqrt(d['i_d']**2 + d['i_q']**2)
    d['p_elec'] = d['u_d']*d['i_d'] + d['u_q']*d['i_q']
    omega = d['motor_speed'] * (2*np.pi/60)
    d['p_mech'] = d['torque'] * omega
    d['p_heat'] = d['p_elec'] - d['p_mech']
    d['cooling_potential'] = (d['coolant'] - d['ambient']) * d['motor_speed']
    d['coolant_ambient_diff'] = d['coolant'] - d['ambient']
    EXOG = RAW_SENSORS + [
        'i_sq_sum', 'i_magnitude', 'p_elec', 'p_mech', 'p_heat',
        'cooling_potential', 'coolant_ambient_diff',
    ]
    return d, EXOG


def add_ar_lags(df_in, ar_order):
    """Add AR lag features for all 4 targets (per profile)."""
    d = df_in.copy()
    ar_cols = []
    for tgt in TARGETS:
        for lag in range(1, ar_order + 1):
            col = f'{tgt}_ar_{lag}'
            d[col] = d.groupby('profile_id')[tgt].shift(lag)
            ar_cols.append(col)
    for col in ar_cols:
        d[col] = d.groupby('profile_id')[col].transform(lambda x: x.ffill().bfill())
    d = d.fillna(0)
    return d, ar_cols


# Build features
train_df, EXOG_FEATS = make_exog_features(train_df)
test_df, _ = make_exog_features(test_df)
train_df, AR_COLS = add_ar_lags(train_df, AR_ORDER)
test_df, _ = add_ar_lags(test_df, AR_ORDER)

# Per-target AR lag columns (only own lags — no cross-contamination)
TGT_AR_COLS = {
    tgt: [f'{tgt}_ar_{lag}' for lag in range(1, AR_ORDER + 1)]
    for tgt in TARGETS
}
# Per-target feature columns
TGT_FEATS = {
    tgt: EXOG_FEATS + TGT_AR_COLS[tgt]
    for tgt in TARGETS
}

n_feats_per_tgt = len(TGT_FEATS[TARGETS[0]])
print(f"  Exogenous: {len(EXOG_FEATS)} | AR lags per target: {AR_ORDER} | "
      f"Features per target: {n_feats_per_tgt}")

# ==========================================
# [4] Per-target NARXNET model & training
# ==========================================
print(f"\n[4/6] Per-Target NARXNET Training "
      f"(PM: wd={PM_WEIGHT_DECAY}, noise={PM_AR_NOISE_STD})")


class NARXNET(nn.Module):
    """
    Single hidden layer FFNN for one target.

    ŷ_i(t) = W₂ · ReLU(W₁ · [X(t), y_i(t-1), y_i(t-2)] + b₁) + b₂
    """
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, 1)

    def forward(self, x):
        return self.fc2(self.relu(self.fc1(x)))


narx_models = {}
narx_scalers_X = {}

total_params = 0

# Pre-build per-target datasets (scaled tensors + loaders)
print("  Preparing per-target datasets...", flush=True)
tgt_datasets = {}
for tgt in TARGETS:
    feats = TGT_FEATS[tgt]
    X_tr = train_df[feats].values.astype(np.float64)
    y_tr = train_df[tgt].values.astype(np.float64)

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    scaler.scale_ = np.where(scaler.scale_ < 1e-10, 1.0, scaler.scale_)
    narx_scalers_X[tgt] = scaler

    X_t = torch.tensor(X_tr_s, dtype=torch.float32)
    y_t = torch.tensor(y_tr, dtype=torch.float32).reshape(-1, 1)
    dataset = TensorDataset(X_t, y_t)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    tgt_datasets[tgt] = {
        'feats': feats,
        'loader': loader,
        'dataset': dataset,
        'n_samples': len(X_tr),
    }

for tgt in TARGETS:
    info = tgt_datasets[tgt]
    feats = info['feats']
    loader = info['loader']
    dataset = info['dataset']

    # Model
    model = NARXNET(input_size=len(feats), hidden_size=HIDDEN_SIZE).to(DEVICE)
    n_p = sum(p.numel() for p in model.parameters())
    total_params += n_p

    # PM: stronger regularization + noise injection on AR lags
    is_pm = (tgt == 'pm')
    wd = PM_WEIGHT_DECAY if is_pm else WEIGHT_DECAY
    noise_std = PM_AR_NOISE_STD if is_pm else 0.0
    # Indices of this target's AR lag columns in its own feature list
    ar_indices = [feats.index(c) for c in TGT_AR_COLS[tgt]]

    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.MSELoss()

    tag = "[PM]" if is_pm else "[STATOR]"
    print(f"  {tag} {tgt}: {n_p:4d} params, {info['n_samples']} samples, "
          f"training...", flush=True)

    t0 = time.time()
    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0
        for Xb, yb in loader:
            Xb, yb = Xb.to(DEVICE), yb.to(DEVICE)

            # Noise injection on AR lags (PM only) for robust recursive inference
            if noise_std > 0:
                noise = torch.randn(Xb.size(0), len(ar_indices),
                                    device=DEVICE) * noise_std
                Xb[:, ar_indices] = Xb[:, ar_indices] + noise

            optimizer.zero_grad()
            loss = criterion(model(Xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item() * Xb.size(0)
        train_loss /= len(dataset)
        scheduler.step()

        if (epoch + 1) % 10 == 0:
            print(f"    Epoch {epoch+1:3d}/{EPOCHS} | "
                  f"Loss: {train_loss:.6f} | "
                  f"LR: {optimizer.param_groups[0]['lr']:.2e}", flush=True)

    narx_models[tgt] = model
    print(f"    Done in {time.time()-t0:.1f}s | "
          f"final loss={train_loss:.6f}", flush=True)

print(f"  Total params (all 4 targets): {total_params:,}")
print(f"  MCU RAM (weights): ~{total_params * 4} bytes")

# ==========================================
# [5] Evaluate: Direct vs Recursive
# ==========================================
print(f"\n[5/6] Evaluate: Direct vs Recursive Prediction")


def predict_direct_per_target(models, scalers, df_in, feat_map):
    """Direct: all AR lags from ground truth — per-target models."""
    preds = np.zeros((len(df_in), len(TARGETS)))
    for i, tgt in enumerate(TARGETS):
        feats = feat_map[tgt]
        X_raw = df_in[feats].values.astype(np.float64)
        X_s = scalers[tgt].transform(X_raw)
        X_t = torch.tensor(X_s, dtype=torch.float32).to(DEVICE)
        models[tgt].eval()
        with torch.no_grad():
            preds[:, i] = models[tgt](X_t).cpu().numpy().ravel()
    return preds


def predict_recursive_per_target(models, scalers, df_profile,
                                   exog_cols, feat_map, ar_cols_map,
                                   ar_order):
    """
    Recursive NARXNET prediction for one profile — per-target models.

    Mixed inference (MCU-compatible):
      - Stator: AR lags from real thermistor measurements
      - PM:     AR lag from model's own past prediction

    Each target uses only its OWN AR lags (no cross-contamination).
    """
    n = len(df_profile)
    preds = np.zeros((n, len(TARGETS)))
    pred_history = {tgt: [] for tgt in TARGETS}

    for t in range(n):
        row = df_profile.iloc[t]

        for tgt_idx, tgt in enumerate(TARGETS):
            feats = feat_map[tgt]
            ar_cols = ar_cols_map[tgt]
            feat_vals = {}

            # Exogenous features
            for c in exog_cols:
                feat_vals[c] = row[c]

            # AR lags (only this target's own)
            for lag in range(1, ar_order + 1):
                ar_col = f'{tgt}_ar_{lag}'
                if tgt in MEASURABLE_TEMPS:
                    # Stator: real measurement from thermistor
                    feat_vals[ar_col] = row[ar_col]
                else:
                    # PM: use past prediction (no ground truth on MCU)
                    if len(pred_history[tgt]) >= lag:
                        feat_vals[ar_col] = pred_history[tgt][-lag]
                    else:
                        feat_vals[ar_col] = row[ar_col]  # cold start: GT

            # Forward pass
            X_row = np.array([[feat_vals[c] for c in feats]], dtype=np.float64)
            X_s = scalers[tgt].transform(X_row)
            X_t = torch.tensor(X_s, dtype=torch.float32).to(DEVICE)

            models[tgt].eval()
            with torch.no_grad():
                pred_val = models[tgt](X_t).cpu().item()

            # Clip to physically plausible range
            pred_val = np.clip(pred_val, -0.5, 2.5)
            preds[t, tgt_idx] = pred_val
            pred_history[tgt].append(pred_val)

    return preds


# Direct prediction
y_test_all = test_df[TARGETS].values.astype(np.float64)
yp_direct = predict_direct_per_target(narx_models, narx_scalers_X,
                                       test_df, TGT_FEATS)

# Recursive prediction
yp_recursive = np.zeros_like(y_test_all)
for pid in TEST_PROFILES:
    mask = test_df['profile_id'] == pid
    profile_df = test_df[mask].copy()
    yp_recursive[mask] = predict_recursive_per_target(
        narx_models, narx_scalers_X, profile_df,
        EXOG_FEATS, TGT_FEATS, TGT_AR_COLS, AR_ORDER)


def print_metrics(y_true, y_pred, label):
    mses = [mean_squared_error(y_true[:, i], y_pred[:, i]) * TEMP_SCALE**2
            for i in range(4)]
    linfs = [np.max(np.abs(y_true[:, i] - y_pred[:, i])) * TEMP_SCALE
             for i in range(4)]
    print(f"\n  {label}:")
    print(f"    avg MSE={np.mean(mses):.3f}C^2, avg Linf={np.mean(linfs):.3f}C")
    for i, tgt in enumerate(TARGETS):
        print(f"      {tgt}: MSE={mses[i]:.3f}C^2, Linf={linfs[i]:.3f}C")
    return mses, linfs


mses_direct, _ = print_metrics(
    test_df[TARGETS].values, yp_direct, "Direct (GT AR lags)")
mses_rec, _ = print_metrics(
    test_df[TARGETS].values, yp_recursive,
    "Recursive (stator: real AR, PM: predicted AR)")

# ==========================================
# [6] Plot
# ==========================================
print(f"\n[6/6] Plotting to {PLOTS_DIR}/")

y_direct = yp_direct * TEMP_SCALE
y_recursive = yp_recursive * TEMP_SCALE
y_true = test_df[TARGETS].values * TEMP_SCALE
test_pids = test_df['profile_id'].values

TARGET_LABELS = {
    'stator_winding': 'Stator Winding Temp (C)',
    'stator_tooth':   'Stator Tooth Temp (C)',
    'stator_yoke':    'Stator Yoke Temp (C)',
    'pm':             'Permanent Magnet Temp (C)',
}

# --- Plot 1: Direct vs Recursive ---
fig, axes = plt.subplots(4, 3, figsize=(22, 20))
for t_idx, tgt in enumerate(TARGETS):
    for p_idx, pid in enumerate(TEST_PROFILES):
        ax = axes[t_idx, p_idx]
        mask = test_pids == pid
        n = mask.sum()
        idx = np.where(mask)[0][:n]
        x = np.arange(n)

        ax.plot(x, y_true[idx, t_idx], '--', color='black',
                linewidth=1.5, alpha=0.7, label='True')
        ax.plot(x, y_direct[idx, t_idx], '-', color='#1f77b4',
                linewidth=1.0, alpha=0.8, label='Direct')
        ax.plot(x, y_recursive[idx, t_idx], '-', color='#d62728',
                linewidth=1.0, alpha=0.8, label='Recursive')

        mse_d = mean_squared_error(y_true[idx, t_idx], y_direct[idx, t_idx])
        mse_r = mean_squared_error(y_true[idx, t_idx], y_recursive[idx, t_idx])
        ax.set_title(f'{tgt} | Profile {pid}\nDirect MSE={mse_d:.2f}  '
                     f'Recursive MSE={mse_r:.2f}',
                     fontsize=8, fontweight='bold')
        ax.set_xlabel('Sample' if t_idx == 3 else '')
        ax.set_ylabel(TARGET_LABELS[tgt] if p_idx == 0 else '', fontsize=8)
        ax.legend(loc='upper right', fontsize=6)
        ax.grid(True, alpha=0.3)
        ax.tick_params(labelsize=7)

fig.suptitle(f'NARXNET (H={HIDDEN_SIZE}, AR={AR_ORDER}) — Direct vs Recursive\n'
             f'(PM: wd={PM_WEIGHT_DECAY}, AR noise={PM_AR_NOISE_STD}) '
             '| Stator: real AR lags | PM: predicted AR lags',
             fontsize=14, fontweight='bold')
fig.tight_layout(rect=[0, 0, 1, 0.97])
fig.savefig(os.path.join(PLOTS_DIR, 'narxnet_direct_vs_recursive.png'),
            dpi=150, bbox_inches='tight')
plt.close(fig)
print("  narxnet_direct_vs_recursive.png")

# --- Plot 2: PM recursive error drift ---
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
pm_idx = TARGETS.index('pm')
for p_idx, pid in enumerate(TEST_PROFILES):
    ax = axes[p_idx]
    mask = test_pids == pid
    idx = np.where(mask)[0]
    n = mask.sum()
    x = np.arange(n)

    pm_true = y_true[idx, pm_idx]
    pm_rec = y_recursive[idx, pm_idx]
    error = pm_rec - pm_true

    ax.fill_between(x, 0, error, alpha=0.3, color='#d62728')
    ax.plot(x, error, '-', color='#d62728', linewidth=0.8)
    ax.axhline(y=0, color='black', linestyle='--', linewidth=0.8)
    ax.set_title(f'Profile {pid} — PM Recursive Error Over Time\n'
                 f'Max |error|={np.max(np.abs(error)):.2f}C',
                 fontsize=10, fontweight='bold')
    ax.set_xlabel('Sample')
    ax.set_ylabel('PM Prediction Error (C)')
    ax.grid(True, alpha=0.3)
    ax.tick_params(labelsize=8)

fig.suptitle('NARXNET — PM Recursive Prediction Error Drift',
             fontsize=13, fontweight='bold')
fig.tight_layout(rect=[0, 0, 1, 0.93])
fig.savefig(os.path.join(PLOTS_DIR, 'narxnet_pm_recursive_error_drift.png'),
            dpi=150, bbox_inches='tight')
plt.close(fig)
print("  narxnet_pm_recursive_error_drift.png")

# --- Plot 3: Error distribution ---
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
for i, tgt in enumerate(TARGETS):
    ax = axes[i // 2, i % 2]
    errors_d = (yp_direct[:, i] - test_df[tgt].values) * TEMP_SCALE
    errors_r = (yp_recursive[:, i] - test_df[tgt].values) * TEMP_SCALE
    ax.hist(errors_d, bins=60, edgecolor='black', alpha=0.5,
            color='#1f77b4', label='Direct')
    ax.hist(errors_r, bins=60, edgecolor='black', alpha=0.5,
            color='#d62728', label='Recursive')
    ax.axvline(x=0, color='black', linestyle='--', linewidth=1)
    ax.set_xlabel('Prediction Error (C)')
    ax.set_ylabel('Frequency')
    ax.set_title(f'{tgt} Error Distribution (Direct vs Recursive)')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
fig.suptitle('NARXNET — Error Distribution: Direct vs Recursive',
             fontsize=14, fontweight='bold')
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig(os.path.join(PLOTS_DIR, 'narxnet_error_distribution.png'),
            dpi=150, bbox_inches='tight')
plt.close(fig)
print("  narxnet_error_distribution.png")

# --- Summary ---
print(f"\n{'='*60}")
print("NARXNET MCU Summary")
print(f"{'='*60}")
print(f"  Model: 4x NARXNET single hidden layer FFNN (per-target)")
print(f"  Architecture per target: {n_feats_per_tgt} → {HIDDEN_SIZE} → 1")
print(f"  Features per target: {len(EXOG_FEATS)} exogenous + "
      f"{AR_ORDER} own AR lags")
print(f"  PM: weight_decay={PM_WEIGHT_DECAY}, AR noise std={PM_AR_NOISE_STD}")
print(f"  Total params: {total_params:,}")
print(f"  MCU RAM (weights): ~{total_params * 4} bytes")
print(f"  MCU RAM (state): {AR_ORDER} floats per target (AR lag history)")
print(f"  Inference per target: ~{n_feats_per_tgt * HIDDEN_SIZE + HIDDEN_SIZE} MACs")
print(f"  Direct avg MSE:  {np.mean(mses_direct):.3f} C^2")
print(f"  Recursive avg MSE: {np.mean(mses_rec):.3f} C^2")
print(f"\nAll plots saved to: {PLOTS_DIR}")
print("Done.")

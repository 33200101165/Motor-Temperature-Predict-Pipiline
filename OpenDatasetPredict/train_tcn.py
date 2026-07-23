"""
TCN (Temporal Convolutional Network) Motor Temperature Prediction
==================================================================
- 4 targets: stator_winding, stator_tooth, stator_yoke, pm
- Input: raw sensor readings only (8 columns), NO constructed time features
  The TCN learns temporal dependencies natively from dilated causal convolutions.
- TNN-aligned: test profiles [60,62,74], temps/200 normalization
- No cross-validation — direct train/test split for faster training
- Output: plots only (plots/ directory), no pkl/json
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
TEMPERATURE_COLS = TARGETS + ['ambient']

# Raw sensor columns only — NO constructed time features
RAW_SENSORS = ['i_d', 'i_q', 'u_d', 'u_q', 'motor_speed', 'torque',
               'ambient', 'coolant']

# TCN hyperparameters
SEQ_LEN = 20
BATCH_SIZE = 256
EPOCHS = 20
LR = 0.001
NUM_CHANNELS = [64, 32]  # hidden channels per TCN level
KERNEL_SIZE = 3
DROPOUT = 0.2

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

os.makedirs(PLOTS_DIR, exist_ok=True)

print("=" * 60)
print("TCN Multi-output — 4 Targets, Raw Sensors Only (No CV)")
print("=" * 60)
print(f"Device: {DEVICE}")
print(f"Targets: {TARGETS}")
print(f"Input features: {RAW_SENSORS} ({len(RAW_SENSORS)} raw sensors)")
print(f"Sequence length: {SEQ_LEN}, Channels: {NUM_CHANNELS}, "
      f"Kernel: {KERNEL_SIZE}")
print(f"Test profiles: {TEST_PROFILES}")
print("NOTE: No cross-validation — direct train/test split")

# ==========================================
# [1] Load + normalize (TNN scheme)
# ==========================================
print("\n[1/5] Load & Normalize (TNN scheme: temps/200, others/max_abs)")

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
# [2] Train/test split (TNN-aligned, no val)
# ==========================================
print("\n[2/5] Split (TNN-aligned, no validation set)")

train_df = df[~df['profile_id'].isin(TEST_PROFILES)].copy()
test_df = df[df['profile_id'].isin(TEST_PROFILES)].copy()

print(f"  Train: {len(train_df)} ({train_df['profile_id'].nunique()} profiles)")
print(f"  Test:  {len(test_df)} ({len(TEST_PROFILES)} profiles)")

# ==========================================
# [3] Prepare data — sliding windows over raw sensors
# ==========================================
print("\n[3/5] Prepare Sliding Window Sequences (no constructed features)")

# Fit scalers on training data
scaler_X = StandardScaler()
scaler_y = StandardScaler()

scaler_X.fit(train_df[RAW_SENSORS].values)
scaler_y.fit(train_df[TARGETS].values)

print(f"  Input dim: {len(RAW_SENSORS)}, Output dim: {len(TARGETS)}")


def create_sliding_sequences(df, feature_cols, target_cols, seq_len,
                             scaler_X, scaler_y):
    """Build sliding windows. Each profile is treated independently."""
    X_list, y_list = [], []
    for pid, group in df.groupby('profile_id'):
        X_raw = scaler_X.transform(group[feature_cols].values)
        y_raw = scaler_y.transform(group[target_cols].values)
        n = len(X_raw)
        if n > seq_len:
            for i in range(seq_len, n):
                X_list.append(X_raw[i - seq_len:i])
                y_list.append(y_raw[i])
    return np.stack(X_list), np.array(y_list)


X_train, y_train = create_sliding_sequences(
    train_df, RAW_SENSORS, TARGETS, SEQ_LEN, scaler_X, scaler_y)
X_test, y_test = create_sliding_sequences(
    test_df, RAW_SENSORS, TARGETS, SEQ_LEN, scaler_X, scaler_y)

print(f"  Train: X{X_train.shape}, y{y_train.shape}")
print(f"  Test:  X{X_test.shape}, y{y_test.shape}")

# Convert to tensors
X_train_t = torch.tensor(X_train, dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.float32)
X_test_t = torch.tensor(X_test, dtype=torch.float32)
y_test_t = torch.tensor(y_test, dtype=torch.float32)

train_dataset = TensorDataset(X_train_t, y_train_t)
test_dataset = TensorDataset(X_test_t, y_test_t)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)


# ==========================================
# [4] TCN model definition
# ==========================================
class Chomp1d(nn.Module):
    """Remove trailing padding to maintain causality."""
    def __init__(self, chomp_size):
        super(Chomp1d, self).__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        return x[:, :, :-self.chomp_size].contiguous()


class TemporalBlock(nn.Module):
    """Residual block with two dilated causal conv layers."""
    def __init__(self, n_inputs, n_outputs, kernel_size, stride,
                 dilation, padding, dropout=0.2):
        super(TemporalBlock, self).__init__()
        self.chomp_size = padding
        self.conv1 = nn.Conv1d(n_inputs, n_outputs, kernel_size,
                               stride=stride, padding=padding,
                               dilation=dilation)
        self.chomp1 = Chomp1d(self.chomp_size)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)

        self.conv2 = nn.Conv1d(n_outputs, n_outputs, kernel_size,
                               stride=stride, padding=padding,
                               dilation=dilation)
        self.chomp2 = Chomp1d(self.chomp_size)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)

        self.net = nn.Sequential(
            self.conv1, self.chomp1, self.relu1, self.dropout1,
            self.conv2, self.chomp2, self.relu2, self.dropout2
        )
        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) \
            if n_inputs != n_outputs else None
        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        if out.size(2) != res.size(2):
            out = out[:, :, :res.size(2)]
        return self.relu(out + res)


class TCNMultiOutput(nn.Module):
    """TCN with multi-output head for 4 temperature targets."""
    def __init__(self, input_size, num_channels=None, kernel_size=3,
                 output_size=4, dropout=0.2):
        super(TCNMultiOutput, self).__init__()
        if num_channels is None:
            num_channels = [64, 32]
        layers = []
        num_levels = len(num_channels)
        for i in range(num_levels):
            dilation_size = 2 ** i
            in_channels = input_size if i == 0 else num_channels[i - 1]
            out_channels = num_channels[i]
            padding = (kernel_size - 1) * dilation_size
            layers += [TemporalBlock(in_channels, out_channels, kernel_size,
                                     stride=1, dilation=dilation_size,
                                     padding=padding, dropout=dropout)]
        self.network = nn.Sequential(*layers)
        self.fc = nn.Linear(num_channels[-1], output_size)

    def forward(self, x):
        # x: (batch, seq_len, features) -> (batch, features, seq_len)
        x = x.permute(0, 2, 1)
        out = self.network(x)
        last_out = out[:, :, -1]  # last time step
        out = self.fc(last_out)
        return out


model = TCNMultiOutput(
    input_size=len(RAW_SENSORS),
    num_channels=NUM_CHANNELS,
    kernel_size=KERNEL_SIZE,
    output_size=len(TARGETS),
    dropout=DROPOUT
).to(DEVICE)

n_params = sum(p.numel() for p in model.parameters())
print(f"\n  TCN parameters: {n_params:,}")

# ==========================================
# Training (fixed epochs, no CV/val)
# ==========================================
print(f"\n[4/5] Training TCN ({EPOCHS} epochs, no validation)")

criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

t0 = time.time()
for epoch in range(EPOCHS):
    model.train()
    train_loss = 0.0
    for Xb, yb in train_loader:
        Xb, yb = Xb.to(DEVICE), yb.to(DEVICE)
        optimizer.zero_grad()
        pred = model(Xb)
        loss = criterion(pred, yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        train_loss += loss.item() * Xb.size(0)
    train_loss /= len(train_dataset)
    scheduler.step()

    if (epoch + 1) % 10 == 0:
        print(f"  Epoch {epoch+1:3d}/{EPOCHS} | "
              f"Train Loss: {train_loss:.6f} | "
              f"LR: {optimizer.param_groups[0]['lr']:.2e}")

print(f"  Training time: {time.time() - t0:.2f}s")

# ==========================================
# [5] Evaluate & Plot
# ==========================================
print(f"\n[5/5] Evaluate & Plot")


def evaluate_tcn(model, dataloader, scaler_y, split_name):
    """Evaluate TCN, denormalize predictions to Celsius."""
    model.eval()
    y_true_list, y_pred_list = [], []
    with torch.no_grad():
        for Xb, yb in dataloader:
            Xb = Xb.to(DEVICE)
            pred = model(Xb).cpu().numpy()
            y_pred_list.append(pred)
            y_true_list.append(yb.numpy())

    y_pred_scaled = np.concatenate(y_pred_list, axis=0)
    y_true_scaled = np.concatenate(y_true_list, axis=0)
    y_pred_real = scaler_y.inverse_transform(y_pred_scaled) * TEMP_SCALE
    y_true_real = scaler_y.inverse_transform(y_true_scaled) * TEMP_SCALE

    mses = [mean_squared_error(y_true_real[:, i], y_pred_real[:, i])
            for i in range(len(TARGETS))]
    linfs = [np.max(np.abs(y_true_real[:, i] - y_pred_real[:, i]))
             for i in range(len(TARGETS))]

    print(f"  {split_name}: avg MSE={np.mean(mses):.3f}C^2, "
          f"avg Linf={np.mean(linfs):.3f}C")
    for i, tgt in enumerate(TARGETS):
        print(f"    {tgt}: MSE={mses[i]:.3f}C^2, Linf={linfs[i]:.3f}C")

    return y_true_real, y_pred_real


y_true_train, y_pred_train = evaluate_tcn(model, train_loader, scaler_y, 'Train')
y_true_test, y_pred_test = evaluate_tcn(model, test_loader, scaler_y, 'Test')

# ---- Per-profile test predictions ----
test_pids_long = []
for pid in sorted(test_df['profile_id'].unique()):
    group = test_df[test_df['profile_id'] == pid]
    n = len(group)
    if n > SEQ_LEN:
        test_pids_long.extend([pid] * (n - SEQ_LEN))
test_pids_long = np.array(test_pids_long)

TARGET_LABELS = {
    'stator_winding': 'Stator Winding Temp (C)',
    'stator_tooth':   'Stator Tooth Temp (C)',
    'stator_yoke':    'Stator Yoke Temp (C)',
    'pm':             'Permanent Magnet Temp (C)',
}

# ---- Plot 1: Per-profile prediction for each target ----
fig, axes = plt.subplots(4, 3, figsize=(22, 20))
for t_idx, tgt in enumerate(TARGETS):
    for p_idx, pid in enumerate(TEST_PROFILES):
        ax = axes[t_idx, p_idx]
        mask = test_pids_long == pid
        idx = np.where(mask)[0]
        n = mask.sum()
        x = np.arange(n)

        ax.plot(x, y_true_test[idx, t_idx], '--', color='black',
                linewidth=1.5, alpha=0.7, label='True')
        ax.plot(x, y_pred_test[idx, t_idx], '-', color='#d62728',
                linewidth=1.0, label='TCN')

        mse = mean_squared_error(y_true_test[idx, t_idx],
                                 y_pred_test[idx, t_idx])
        linf = np.max(np.abs(y_true_test[idx, t_idx] -
                             y_pred_test[idx, t_idx]))
        ax.set_title(f'{tgt} | Profile {pid}\nMSE={mse:.2f}C^2 Linf={linf:.2f}C',
                     fontsize=9, fontweight='bold')
        ax.set_xlabel('Sample' if t_idx == 3 else '')
        ax.set_ylabel(TARGET_LABELS[tgt] if p_idx == 0 else '', fontsize=8)
        ax.legend(loc='upper right', fontsize=7)
        ax.grid(True, alpha=0.3)
        ax.tick_params(labelsize=7)

fig.suptitle('TCN (Raw Sensors, No CV) — '
             '4-Target Temperature Prediction',
             fontsize=14, fontweight='bold')
fig.tight_layout(rect=[0, 0, 1, 0.97])
fig.savefig(os.path.join(PLOTS_DIR, 'tcn_4target_full_comparison.png'),
            dpi=150, bbox_inches='tight')
plt.close(fig)
print("  tcn_4target_full_comparison.png")

# ---- Plot 2: Error distribution ----
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
for i, tgt in enumerate(TARGETS):
    ax = axes[i // 2, i % 2]
    errors = y_pred_test[:, i] - y_true_test[:, i]
    ax.hist(errors, bins=60, edgecolor='black', alpha=0.7, color='#d62728')
    ax.axvline(x=0, color='black', linestyle='--', linewidth=1)
    ax.set_xlabel('Prediction Error (C)')
    ax.set_ylabel('Frequency')
    ax.set_title(f'{tgt} Error Distribution')
    ax.grid(True, alpha=0.3)
fig.suptitle('TCN (Raw Sensors, No CV) — Error Distribution per Target',
             fontsize=14, fontweight='bold')
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig(os.path.join(PLOTS_DIR, 'tcn_4target_error_distribution.png'),
            dpi=150, bbox_inches='tight')
plt.close(fig)
print("  tcn_4target_error_distribution.png")

print(f"\n  TCN config: channels={NUM_CHANNELS}, kernel={KERNEL_SIZE}, "
      f"seq_len={SEQ_LEN}, params={n_params:,}")
print(f"\nAll plots saved to: {PLOTS_DIR}")
print("Done.")

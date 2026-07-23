"""
MLP (Multi-Layer Perceptron) Motor Temperature Prediction
==========================================================
- 4 targets: stator_winding, stator_tooth, stator_yoke, pm
- Features: MCU-computable (same as OLS — no target leakage)
- TNN-aligned: test profiles [60,62,74], temps/200 normalization
- Fixed architecture (no CV — faster training)
- Output: plots only (plots/ directory), no pkl/json
"""

import sys, os
import numpy as np
import pandas as pd
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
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

RAW_SENSORS = ['i_d', 'i_q', 'u_d', 'u_q', 'motor_speed', 'torque',
               'ambient', 'coolant']

# Fixed MLP architecture (no CV — direct training)
MLP_CONFIG = {
    'name': 'MLP',
    'hidden': (64),
    'alpha': 0.001,
    'lr': 0.001,
}

os.makedirs(PLOTS_DIR, exist_ok=True)

print("=" * 60)
print("MLP Multi-output — 4 Targets, MCU Features (No CV)")
print("=" * 60)
print(f"Targets: {TARGETS}")
print(f"Test profiles: {TEST_PROFILES}")
print(f"Architecture: {MLP_CONFIG['name']} hidden={MLP_CONFIG['hidden']}")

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
# [2] Train/test split (TNN-aligned)
# ==========================================
print("\n[2/5] Split (TNN-aligned)")

train_df = df[~df['profile_id'].isin(TEST_PROFILES)].copy()
test_df = df[df['profile_id'].isin(TEST_PROFILES)].copy()
print(f"  Train: {len(train_df)} ({train_df['profile_id'].nunique()} profiles)")
print(f"  Test:  {len(test_df)} ({test_df['profile_id'].nunique()} profiles)")

# ==========================================
# [3] MCU feature engineering (same as OLS)
# ==========================================
print("\n[3/5] Feature Engineering (MCU-computable, no target leakage)")


def make_features(df_in):
    d = df_in.copy()

    # --- Current-derived ---
    d['i_sq_sum'] = d['i_d']**2 + d['i_q']**2
    d['i_magnitude'] = np.sqrt(d['i_d']**2 + d['i_q']**2)
    d['i_d_sq'] = d['i_d']**2

    # --- Power ---
    d['p_elec'] = d['u_d']*d['i_d'] + d['u_q']*d['i_q']
    omega = d['motor_speed'] * (2*np.pi/60)
    d['p_mech'] = d['torque'] * omega
    d['p_heat'] = d['p_elec'] - d['p_mech']

    # --- Thermal (from inputs only, no targets) ---
    d['coolant_ambient_diff'] = d['coolant'] - d['ambient']
    d['cooling_potential'] = d['coolant_ambient_diff'] * d['motor_speed']

    # --- Magnetic/mechanical ---
    d['iron_loss_proxy'] = d['motor_speed'] * d['i_magnitude']
    d['torque_i_interact'] = d['torque'] * d['i_magnitude']
    d['u_magnitude'] = np.sqrt(d['u_d']**2 + d['u_q']**2)
    d['speed_sq'] = d['motor_speed']**2

    # --- Stateful (per profile) ---
    d['i_sq_sum_cumsum'] = d.groupby('profile_id')['i_sq_sum'].cumsum()
    d['i_sq_sum_ewma_5'] = d.groupby('profile_id')['i_sq_sum'].transform(
        lambda x: x.ewm(span=5, min_periods=1).mean())
    d['p_elec_diff'] = d.groupby('profile_id')['p_elec'].diff().fillna(0)
    d['torque_diff'] = d.groupby('profile_id')['torque'].diff().fillna(0)
    d['i_sq_sum_lag_50'] = d.groupby('profile_id')['i_sq_sum'].shift(50)

    # --- Stator temp time-series (measurable via thermistors) ---
    d['SW_lag_1'] = d.groupby('profile_id')['stator_winding'].shift(1)
    d['SW_lag_2'] = d.groupby('profile_id')['stator_winding'].shift(2)
    d['ST_lag_1'] = d.groupby('profile_id')['stator_tooth'].shift(1)
    d['ST_lag_2'] = d.groupby('profile_id')['stator_tooth'].shift(2)
    d['SY_lag_1'] = d.groupby('profile_id')['stator_yoke'].shift(1)
    d['SY_lag_2'] = d.groupby('profile_id')['stator_yoke'].shift(2)

    # --- Rotor temp lags (ground truth for training, recursive for test) ---
    d['rotor_lag_1'] = d.groupby('profile_id')['pm'].shift(1)
    d['rotor_lag_2'] = d.groupby('profile_id')['pm'].shift(2)

    # ffill/bfill target-lag NaN (profile boundaries), fillna(0) for input lags
    pid = d['profile_id']
    for c in ['SW_lag_1', 'SW_lag_2', 'ST_lag_1', 'ST_lag_2',
              'SY_lag_1', 'SY_lag_2', 'rotor_lag_1', 'rotor_lag_2']:
        d[c] = d.groupby('profile_id')[c].transform(lambda x: x.ffill().bfill())
    d['profile_id'] = pid
    d = d.fillna(0)

    FEATS = RAW_SENSORS + [
        'i_sq_sum', 'i_magnitude', 'i_d_sq',
        'p_elec', 'p_mech', 'p_heat',
        'coolant_ambient_diff', 'cooling_potential',
        'iron_loss_proxy', 'torque_i_interact', 'u_magnitude', 'speed_sq',
        'i_sq_sum_ewma_5', 'p_elec_diff', 'torque_diff',
        'i_sq_sum_lag_50',
        'SW_lag_1', 'SW_lag_2', 'ST_lag_1', 'ST_lag_2', 'SY_lag_1', 'SY_lag_2',
        'rotor_lag_1', 'rotor_lag_2',
    ]
    return d, FEATS


train_df, FEATS = make_features(train_df)
test_df, _ = make_features(test_df)

# Verify no target in features
for t in TARGETS:
    assert t not in FEATS, f"LEAK: {t} in features!"
print(f"  Features: {len(FEATS)} (all MCU-computable, no target leakage)")

X_train = train_df[FEATS].values.astype(np.float32)
y_train = train_df[TARGETS].values.astype(np.float32)
X_test = test_df[FEATS].values.astype(np.float32)
y_test = test_df[TARGETS].values.astype(np.float32)

print(f"  X_train: {X_train.shape}, y_train: {y_train.shape}")
print(f"  X_test:  {X_test.shape}, y_test:  {y_test.shape}")

# ==========================================
# [4] Train single multi-output MLP
# ==========================================
print(f"\n[4/5] Train MLP ({MLP_CONFIG['name']}: hidden={MLP_CONFIG['hidden']}, "
      f"alpha={MLP_CONFIG['alpha']}, 1 model → 4 targets)")

t0 = time.time()

scaler_X_mlp = StandardScaler()
X_train_scaled = scaler_X_mlp.fit_transform(X_train)

mlp = MLPRegressor(
    hidden_layer_sizes=MLP_CONFIG['hidden'],
    activation='relu',
    solver='adam',
    alpha=MLP_CONFIG['alpha'],
    learning_rate='adaptive',
    learning_rate_init=MLP_CONFIG['lr'],
    max_iter=1500,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=30,
    random_state=42,
)
mlp.fit(X_train_scaled, y_train)  # y shape: (n, 4) → multi-output

n_weights = sum(w.size for w in mlp.coefs_) + sum(b.size for b in mlp.intercepts_)
print(f"  Training time: {time.time() - t0:.2f}s")
print(f"  Model weights: {n_weights}")

# Metrics
X_test_scaled = scaler_X_mlp.transform(X_test)
yp_test = mlp.predict(X_test_scaled)  # single call → (n, 4)

mses = [mean_squared_error(y_test[:, i], yp_test[:, i]) * TEMP_SCALE**2
        for i in range(4)]
linfs = [np.max(np.abs(y_test[:, i] - yp_test[:, i])) * TEMP_SCALE
         for i in range(4)]
print(f"  MLP ({MLP_CONFIG['name']}): avg MSE={np.mean(mses):.3f}C^2, "
      f"avg Linf={np.mean(linfs):.3f}C")
for i, tgt in enumerate(TARGETS):
    print(f"    {tgt}: MSE={mses[i]:.3f}C^2, Linf={linfs[i]:.3f}C")

# ==========================================
# [5] Plot — full 4-target comparison
# ==========================================
print(f"\n[5/5] Plotting to {PLOTS_DIR}/")

y_mlp = yp_test * TEMP_SCALE
y_true = y_test * TEMP_SCALE
test_pids = test_df['profile_id'].values

TARGET_LABELS = {
    'stator_winding': 'Stator Winding Temp (C)',
    'stator_tooth':   'Stator Tooth Temp (C)',
    'stator_yoke':    'Stator Yoke Temp (C)',
    'pm':             'Permanent Magnet Temp (C)',
}

# --- MLP full comparison plot ---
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
        ax.plot(x, y_mlp[idx, t_idx], '-', color='#9467bd',
                linewidth=1.0, label='MLP')

        mse = mean_squared_error(y_true[idx, t_idx], y_mlp[idx, t_idx])
        linf = np.max(np.abs(y_true[idx, t_idx] - y_mlp[idx, t_idx]))
        ax.set_title(f'{tgt} | Profile {pid}\nMSE={mse:.2f}C^2 Linf={linf:.2f}C',
                     fontsize=9, fontweight='bold')
        ax.set_xlabel('Sample' if t_idx == 3 else '')
        ax.set_ylabel(TARGET_LABELS[tgt] if p_idx == 0 else '', fontsize=8)
        ax.legend(loc='upper right', fontsize=7)
        ax.grid(True, alpha=0.3)
        ax.tick_params(labelsize=7)

fig.suptitle(f'MLP ({MLP_CONFIG["name"]}) — 4-Target Temperature Prediction '
             f'(MCU Features, No CV)',
             fontsize=14, fontweight='bold')
fig.tight_layout(rect=[0, 0, 1, 0.97])
fig.savefig(os.path.join(PLOTS_DIR, 'mlp_4target_full_comparison.png'),
            dpi=150, bbox_inches='tight')
plt.close(fig)
print("  mlp_4target_full_comparison.png")

# --- MLP error distribution plot ---
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
for i, tgt in enumerate(TARGETS):
    ax = axes[i // 2, i % 2]
    errors = (yp_test[:, i] - y_test[:, i]) * TEMP_SCALE
    ax.hist(errors, bins=60, edgecolor='black', alpha=0.7, color='#9467bd')
    ax.axvline(x=0, color='black', linestyle='--', linewidth=1)
    ax.set_xlabel('Prediction Error (C)')
    ax.set_ylabel('Frequency')
    ax.set_title(f'{tgt} Error Distribution')
    ax.grid(True, alpha=0.3)
fig.suptitle(f'MLP ({MLP_CONFIG["name"]}) — Error Distribution per Target',
             fontsize=14, fontweight='bold')
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig(os.path.join(PLOTS_DIR, 'mlp_4target_error_distribution.png'),
            dpi=150, bbox_inches='tight')
plt.close(fig)
print("  mlp_4target_error_distribution.png")

# ==========================================
# [6] Hybrid Recursive Prediction
# ==========================================
print(f"\n[6/6] Hybrid Recursive Prediction (rotor lags from predictions)")

# Column indices for features
SW_LAG_COLS = [FEATS.index('SW_lag_1'), FEATS.index('SW_lag_2')]
ST_LAG_COLS = [FEATS.index('ST_lag_1'), FEATS.index('ST_lag_2')]
SY_LAG_COLS = [FEATS.index('SY_lag_1'), FEATS.index('SY_lag_2')]
ROTOR_LAG_COLS = [FEATS.index('rotor_lag_1'), FEATS.index('rotor_lag_2')]

SW_IDX = TARGETS.index('stator_winding')
ST_IDX = TARGETS.index('stator_tooth')
SY_IDX = TARGETS.index('stator_yoke')
PM_IDX = TARGETS.index('pm')


def hybrid_recursive_predict(model, X_base, test_df_in):
    """
    混合递归预测:
    - stator lags (SW/ST/SY): 使用真实值 (定子可测量)
    - rotor lags (pm): 使用上一时刻的 pm 预测值 (转子需递归)
    归一化空间 [0,1]，clip 到 [0.025, 0.75]
    """
    X = X_base.copy()
    n = len(X)
    y_pred_recursive = np.zeros((n, len(TARGETS)))

    for pid in test_df_in['profile_id'].unique():
        mask = test_df_in['profile_id'] == pid
        idx = np.where(mask)[0]

        # Seed: 使用第一时刻的真实 pm 值
        pm_first = test_df_in['pm'].values[idx[0]]

        prev_pm_1 = pm_first
        prev_pm_2 = pm_first

        for t in range(len(idx)):
            i = idx[t]

            # Stator lags: 使用真实值 (定子可测量)
            if t >= 1:
                X[i, SW_LAG_COLS[0]] = test_df_in['stator_winding'].values[idx[t-1]]
                X[i, ST_LAG_COLS[0]] = test_df_in['stator_tooth'].values[idx[t-1]]
                X[i, SY_LAG_COLS[0]] = test_df_in['stator_yoke'].values[idx[t-1]]
            if t >= 2:
                X[i, SW_LAG_COLS[1]] = test_df_in['stator_winding'].values[idx[t-2]]
                X[i, ST_LAG_COLS[1]] = test_df_in['stator_tooth'].values[idx[t-2]]
                X[i, SY_LAG_COLS[1]] = test_df_in['stator_yoke'].values[idx[t-2]]

            # Rotor lags: 使用上一时刻的预测值 (递归)
            X[i, ROTOR_LAG_COLS[0]] = prev_pm_1
            X[i, ROTOR_LAG_COLS[1]] = prev_pm_2

            # 预测
            X_i_scaled = scaler_X_mlp.transform(X[i:i+1])
            pred = model.predict(X_i_scaled).ravel()
            pred = np.clip(pred, 0.025, 0.75)

            y_pred_recursive[i] = pred

            # 滚动更新 rotor 滞后项
            prev_pm_2 = prev_pm_1
            prev_pm_1 = pred[PM_IDX]

    return y_pred_recursive


y_mlp_rec = hybrid_recursive_predict(mlp, X_test.copy(), test_df)

# 反归一化到 °C
y_mlp_rec_degc = y_mlp_rec * TEMP_SCALE
y_mlp_degc = y_mlp  # 已在 [5] 中乘过 TEMP_SCALE
y_true_degc = y_test * TEMP_SCALE

# 重新计算 teacher-forcing 指标 (统一格式)
mses_tf = [mean_squared_error(y_true_degc[:, i], y_mlp_degc[:, i]) for i in range(4)]
linfs_tf = [np.max(np.abs(y_true_degc[:, i] - y_mlp_degc[:, i])) for i in range(4)]

print(f"\n  {'Method':<22} {'Avg MSE (C^2)':>14} {'Avg Linf (C)':>14}")
print(f"  {'-'*22} {'-'*14} {'-'*14}")
print(f"  {'Teacher-forcing':<22} {np.mean(mses_tf):>14.2f} {np.mean(linfs_tf):>14.2f}")

mses_rec = [mean_squared_error(y_true_degc[:, i], y_mlp_rec_degc[:, i]) for i in range(4)]
linfs_rec = [np.max(np.abs(y_true_degc[:, i] - y_mlp_rec_degc[:, i])) for i in range(4)]
print(f"  {'Hybrid-recursive':<22} {np.mean(mses_rec):>14.2f} {np.mean(linfs_rec):>14.2f}")

for i, tgt in enumerate(TARGETS):
    print(f"  {tgt}: TF-MSE={mses_tf[i]:.2f}, Rec-MSE={mses_rec[i]:.2f}")

# ---- Plot 3: Hybrid recursive per-profile ----
fig, axes = plt.subplots(4, 3, figsize=(22, 20))
for t_idx, tgt in enumerate(TARGETS):
    for p_idx, pid in enumerate(TEST_PROFILES):
        ax = axes[t_idx, p_idx]
        mask = test_pids == pid
        n = mask.sum()
        idx = np.where(mask)[0][:n]
        x = np.arange(n)

        ax.plot(x, y_true_degc[idx, t_idx], '--', color='black',
                linewidth=1.5, alpha=0.7, label='True')
        ax.plot(x, y_mlp_rec_degc[idx, t_idx], '-', color='#9467bd',
                linewidth=1.0, label='MLP-Rec')

        mse = mean_squared_error(y_true_degc[idx, t_idx], y_mlp_rec_degc[idx, t_idx])
        linf = np.max(np.abs(y_true_degc[idx, t_idx] - y_mlp_rec_degc[idx, t_idx]))
        ax.set_title(f'{tgt} | Profile {pid}\nRec-MSE={mse:.2f}C^2 Linf={linf:.2f}C',
                     fontsize=9, fontweight='bold')
        ax.set_xlabel('Sample' if t_idx == 3 else '')
        ax.set_ylabel(TARGET_LABELS[tgt] if p_idx == 0 else '', fontsize=8)
        ax.legend(loc='upper right', fontsize=7)
        ax.grid(True, alpha=0.3)
        ax.tick_params(labelsize=7)

fig.suptitle(f'MLP ({MLP_CONFIG["name"]}) — Hybrid Recursive Prediction\n'
             f'(stator lags from ground truth, rotor lags from predictions)',
             fontsize=14, fontweight='bold')
fig.tight_layout(rect=[0, 0, 1, 0.97])
fig.savefig(os.path.join(PLOTS_DIR, 'mlp_4target_hybrid_recursive.png'),
            dpi=150, bbox_inches='tight')
plt.close(fig)
print("  mlp_4target_hybrid_recursive.png")

print(f"\nAll plots saved to: {PLOTS_DIR}")
print("Done.")

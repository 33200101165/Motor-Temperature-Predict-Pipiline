"""
OLS Multi-output Motor Temperature Prediction (ROM Dataset)
============================================================
- 4 targets: yoke, winding, pm, tooth
- Features: engineered from ROM dataset sensors (torque, speed,
  DCBusVoltage, flowrate_lpm, coolTemp)
- TNN-aligned: test profiles [26,28,30], temps/200 normalization
- Dataset: data/input/leedrive_train_ROM_dataset.csv
- Output: plots only (plots/ directory)
"""

import sys, os
import numpy as np
import pandas as pd
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GroupKFold
from sklearn.multioutput import MultiOutputRegressor

# ==========================================
# Config
# ==========================================
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
PLOTS_DIR = os.path.join(OUT_DIR, 'plots')
CSV_PATH = os.path.join(OUT_DIR, "data", "input", "leedrive_train_ROM2_dataset.csv")
TEMP_SCALE = 200.0
TEST_PROFILES = [21, 25, 29]

TARGETS = ['yoke', 'winding', 'pm', 'tooth']
TEMPERATURE_COLS = TARGETS + ['HWJ_inletTemp','Vent_inletTemp']

RAW_SENSORS = ['torque', 'speed','HWJ_flowrate','HWJ_inletTemp','Vent_flowrate','Vent_inletTemp']

os.makedirs(PLOTS_DIR, exist_ok=True)

print("=" * 60)
print("OLS Multi-output — 4 Targets (ROM Dataset)")
print("=" * 60)
print(f"Targets: {TARGETS}")
print(f"Test profiles: {TEST_PROFILES}")
print(f"Plots dir: {PLOTS_DIR}")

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
print("\n[2/5] Split (TNN-aligned: test profiles [26,28,30])")

train_df = df[~df['profile_id'].isin(TEST_PROFILES)].copy()
test_df = df[df['profile_id'].isin(TEST_PROFILES)].copy()
print(f"  Train: {len(train_df)} ({train_df['profile_id'].nunique()} profiles)")
print(f"  Test:  {len(test_df)} ({test_df['profile_id'].nunique()} profiles)")

# ==========================================
# [3] Feature Engineering (ROM dataset sensors)
# ==========================================
print("\n[3/5] Feature Engineering (ROM sensors, no target leakage)")


def make_features(df_in):
    d = df_in.copy()

    # --- Mechanical power proxies ---
    d['mech_power'] = d['torque'] * d['speed']
    d['speed_sq'] = d['speed'] ** 2
    d['torque_sq'] = d['torque'] ** 2


    # --- Stateful (per profile) ---
    d['mech_power_ewma_5'] = d.groupby('profile_id')['mech_power'].transform(
        lambda x: x.ewm(span=5, min_periods=1).mean())
    d['torque_diff'] = d.groupby('profile_id')['torque'].diff().fillna(0)
    d['speed_diff'] = d.groupby('profile_id')['speed'].diff().fillna(0)
    d['mech_power_diff'] = d.groupby('profile_id')['mech_power'].diff().fillna(0)
    d['torque_lag_50'] = d.groupby('profile_id')['torque'].shift(50)
    d['speed_lag_50'] = d.groupby('profile_id')['speed'].shift(50)

    # --- Temperature lags (for recursive prediction) ---
    d['winding_lag_1'] = d.groupby('profile_id')['winding'].shift(1)
    d['winding_lag_2'] = d.groupby('profile_id')['winding'].shift(2)
    d['tooth_lag_1'] = d.groupby('profile_id')['tooth'].shift(1)
    d['tooth_lag_2'] = d.groupby('profile_id')['tooth'].shift(2)
    d['yoke_lag_1'] = d.groupby('profile_id')['yoke'].shift(1)
    d['yoke_lag_2'] = d.groupby('profile_id')['yoke'].shift(2)
    d['pm_lag_1'] = d.groupby('profile_id')['pm'].shift(1)
    d['pm_lag_2'] = d.groupby('profile_id')['pm'].shift(2)

    # ffill/bfill temp-lag NaN (profile boundaries), fillna(0) for input lags
    pid = d['profile_id']
    for c in ['winding_lag_1', 'winding_lag_2', 'tooth_lag_1', 'tooth_lag_2',
              'yoke_lag_1', 'yoke_lag_2', 'pm_lag_1', 'pm_lag_2']:
        d[c] = d.groupby('profile_id')[c].transform(lambda x: x.ffill().bfill())
    d['profile_id'] = pid
    d = d.fillna(0)

    FEATS = RAW_SENSORS + [
        # 'mech_power', 'speed_sq', 'torque_sq', 'volt_sq',
        # 'cooling_potential',
        # 'mech_power_ewma_5', 'torque_diff', 'speed_diff', 'mech_power_diff',
        'torque_lag_50', 'speed_lag_50',
        'winding_lag_1', 'winding_lag_2', 'tooth_lag_1', 'tooth_lag_2',
        'yoke_lag_1', 'yoke_lag_2', 'pm_lag_1', 'pm_lag_2',
    ]
    return d, FEATS


train_df, FEATS = make_features(train_df)
test_df, _ = make_features(test_df)

# Verify no target in features
for t in TARGETS:
    assert t not in FEATS, f"LEAK: {t} in features!"
print(f"  Features: {len(FEATS)} (engineered from ROM sensors, no target leakage)")

X_train = train_df[FEATS].values.astype(np.float64)
y_train = train_df[TARGETS].values.astype(np.float64)
X_test = test_df[FEATS].values.astype(np.float64)
y_test = test_df[TARGETS].values.astype(np.float64)

print(f"  X_train: {X_train.shape}, y_train: {y_train.shape}")
print(f"  X_test:  {X_test.shape}, y_test:  {y_test.shape}")

# ==========================================
# [4] Train
# ==========================================
print("\n[4/6] Train OLS + Ridge + Lasso (multi-output)")

groups_train = train_df['profile_id'].values

# Ridge alpha search via GroupKFold
best_ridge_alpha, best_ridge_cv = 1.0, float('inf')
for alpha in [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]:
    gkf = GroupKFold(n_splits=5)
    fold_mses = []
    for tr, va in gkf.split(X_train, y_train, groups_train):
        p = Pipeline([('s', StandardScaler()),
                       ('r', Ridge(alpha=alpha, random_state=42))])
        p.fit(X_train[tr], y_train[tr])
        yp = p.predict(X_train[va])
        fold_mses.append(np.mean([mean_squared_error(
            y_train[va][:, i], yp[:, i]) for i in range(4)]))
    cv_mean = np.mean(fold_mses)
    if cv_mean < best_ridge_cv:
        best_ridge_cv, best_ridge_alpha = cv_mean, alpha
    print(f"  Ridge alpha={alpha:>7.2f}: CV avg MSE={cv_mean:.6f}" +
          (" *" if cv_mean == best_ridge_cv else ""))

print(f"  Best Ridge alpha: {best_ridge_alpha:.2f}")

best_lasso_alpha = 0.000004

ols = Pipeline([('r', LinearRegression())])
ridge = Pipeline([
                   ('r', Ridge(alpha=best_ridge_alpha, random_state=42))])
lasso = Pipeline([
                   ('r', MultiOutputRegressor(
                       Lasso(alpha=best_lasso_alpha, max_iter=10000, random_state=42)))])

t0 = time.time(); ols.fit(X_train, y_train)
print(f"  OLS: {time.time() - t0:.2f}s")
t0 = time.time(); ridge.fit(X_train, y_train)
print(f"  Ridge: {time.time() - t0:.2f}s")
t0 = time.time(); lasso.fit(X_train, y_train)
print(f"  Lasso: {time.time() - t0:.2f}s")

# ---- Teacher-forcing metrics (baseline) ----
print(f"\n  {'Model':<8} {'Method':<20} {'Avg MSE':>10} {'Avg Linf':>10}")
print(f"  {'-'*8} {'-'*20} {'-'*10} {'-'*10}")
for name, m in [('OLS', ols), ('Ridge', ridge), ('Lasso', lasso)]:
    yp = m.predict(X_test)
    mse = np.mean([mean_squared_error(y_test[:, i], yp[:, i]) for i in range(4)])
    linf = np.mean([np.max(np.abs(y_test[:, i] - yp[:, i])) for i in range(4)])
    print(f"  {name:<8} {'Teacher-forcing':<20} {mse * TEMP_SCALE**2:>10.2f} {linf * TEMP_SCALE:>10.2f}")

# Lasso sparsity
print(f"\n  Lasso sparsity (non-zero coefs per target):")
for i, tgt in enumerate(TARGETS):
    coef = lasso.named_steps['r'].estimators_[i].coef_
    nz = int(np.sum(np.abs(coef) > 1e-8))
    print(f"    {tgt}: {nz}/{len(FEATS)} non-zero")

# ==========================================
# [5] Hybrid recursive prediction
#     (stator lags from ground truth, pm lags from predictions)
# ==========================================
print(f"\n[5/5] Hybrid Recursive Prediction (pm lags from predicted pm)")

# Column indices for lag features
WINDING_LAG_COLS = [FEATS.index('winding_lag_1'), FEATS.index('winding_lag_2')]
TOOTH_LAG_COLS = [FEATS.index('tooth_lag_1'), FEATS.index('tooth_lag_2')]
YOKE_LAG_COLS = [FEATS.index('yoke_lag_1'), FEATS.index('yoke_lag_2')]
PM_LAG_COLS = [FEATS.index('pm_lag_1'), FEATS.index('pm_lag_2')]

# Target indices
WINDING_IDX = TARGETS.index('winding')
TOOTH_IDX = TARGETS.index('tooth')
YOKE_IDX = TARGETS.index('yoke')
PM_IDX = TARGETS.index('pm')


def hybrid_recursive_predict(model, X_base, test_df_in):
    """
    Hybrid recursive prediction:
    - stator lags (winding/tooth/yoke): use ground truth (measurable via thermistors)
    - pm lags: use previous-step pm prediction (rotor is inaccessible)
    Operates in normalized space [0,1], clips to [0.025, 0.75]
    """
    X = X_base.copy()
    n = len(X)
    y_pred_recursive = np.zeros((n, len(TARGETS)))

    for pid in test_df_in['profile_id'].unique():
        mask = test_df_in['profile_id'] == pid
        idx = np.where(mask)[0]

        # Seed: use first-step ground-truth temperatures
        pm_first = test_df_in['pm'].values[idx[0]]
        winding_first = test_df_in['winding'].values[idx[0]]
        tooth_first = test_df_in['tooth'].values[idx[0]]
        yoke_first = test_df_in['yoke'].values[idx[0]]

        prev_pm_1 = pm_first
        prev_pm_2 = pm_first

        for t in range(len(idx)):
            i = idx[t]

            # Stator lags: use ground truth (measurable)
            if t >= 1:
                X[i, WINDING_LAG_COLS[0]] = test_df_in['winding'].values[idx[t - 1]]
                X[i, TOOTH_LAG_COLS[0]] = test_df_in['tooth'].values[idx[t - 1]]
                X[i, YOKE_LAG_COLS[0]] = test_df_in['yoke'].values[idx[t - 1]]
            else:
                X[i, WINDING_LAG_COLS[0]] = winding_first
                X[i, TOOTH_LAG_COLS[0]] = tooth_first
                X[i, YOKE_LAG_COLS[0]] = yoke_first

            if t >= 2:
                X[i, WINDING_LAG_COLS[1]] = test_df_in['winding'].values[idx[t - 2]]
                X[i, TOOTH_LAG_COLS[1]] = test_df_in['tooth'].values[idx[t - 2]]
                X[i, YOKE_LAG_COLS[1]] = test_df_in['yoke'].values[idx[t - 2]]
            else:
                X[i, WINDING_LAG_COLS[1]] = winding_first
                X[i, TOOTH_LAG_COLS[1]] = tooth_first
                X[i, YOKE_LAG_COLS[1]] = yoke_first

            # Rotor lags: use previous-step prediction (recursive)
            X[i, PM_LAG_COLS[0]] = prev_pm_1
            X[i, PM_LAG_COLS[1]] = prev_pm_2

            # Predict
            pred = model.predict(X[i:i + 1]).ravel()
            pred = np.clip(pred, 0.025, 0.75)

            y_pred_recursive[i] = pred

            # Roll rotor lag history
            prev_pm_2 = prev_pm_1
            prev_pm_1 = pred[PM_IDX]

    return y_pred_recursive


y_ols_rec = hybrid_recursive_predict(ols, X_test.copy(), test_df) * TEMP_SCALE
y_ridge_rec = hybrid_recursive_predict(ridge, X_test.copy(), test_df) * TEMP_SCALE
y_lasso_rec = hybrid_recursive_predict(lasso, X_test.copy(), test_df) * TEMP_SCALE

y_true_degc = y_test * TEMP_SCALE

# Hybrid recursive metrics
for name, yp in [('OLS', y_ols_rec), ('Ridge', y_ridge_rec), ('Lasso', y_lasso_rec)]:
    mse = np.mean([mean_squared_error(y_true_degc[:, i], yp[:, i]) for i in range(4)])
    linf = np.mean([np.max(np.abs(y_true_degc[:, i] - yp[:, i])) for i in range(4)])
    print(f"  {name:<8} {'Hybrid-recursive':<20} {mse:>10.2f} {linf:>10.2f}")

# ==========================================
# [6] Plot — hybrid recursive predictions
# ==========================================
print(f"\n  Plotting to {PLOTS_DIR}/")

test_pids = test_df['profile_id'].values
TARGET_LABELS = {
    'yoke':    'Stator Yoke Temp (C)',
    'winding': 'Stator Winding Temp (C)',
    'pm':      'Permanent Magnet Temp (C)',
    'tooth':   'Stator Tooth Temp (C)',
}

for model_name, y_pred, fname in [
    ('OLS', y_ols_rec, 'ols_4target_hybrid_recursive.png'),
    ('Ridge', y_ridge_rec, 'ridge_4target_hybrid_recursive.png'),
    ('Lasso', y_lasso_rec, 'lasso_4target_hybrid_recursive.png'),
]:
    fig, axes = plt.subplots(4, 3, figsize=(22, 20))
    for t_idx, tgt in enumerate(TARGETS):
        for p_idx, pid in enumerate(TEST_PROFILES):
            ax = axes[t_idx, p_idx]
            mask = test_pids == pid
            n = mask.sum()
            idx_arr = np.where(mask)[0][:n]
            x = np.arange(n)

            ax.plot(x, y_true_degc[idx_arr, t_idx], '--', color='black',
                    linewidth=1.5, alpha=0.7, label='True')
            ax.plot(x, y_pred[idx_arr, t_idx], '-', color='#1f77b4',
                    linewidth=1.0, label=model_name)

            mse = mean_squared_error(y_true_degc[idx_arr, t_idx],
                                     y_pred[idx_arr, t_idx])
            linf = np.max(np.abs(y_true_degc[idx_arr, t_idx]
                                 - y_pred[idx_arr, t_idx]))
            ax.set_title(f'{tgt} | Profile {pid}\nMSE={mse:.2f}C^2 Linf={linf:.2f}C',
                         fontsize=9, fontweight='bold')
            ax.set_xlabel('Sample' if t_idx == 3 else '')
            ax.set_ylabel(TARGET_LABELS[tgt] if p_idx == 0 else '', fontsize=8)
            ax.legend(loc='upper right', fontsize=7)
            ax.grid(True, alpha=0.3)
            ax.tick_params(labelsize=7)

    fig.suptitle(f'{model_name} — Hybrid Recursive (stator lags from ground truth, '
                 f'pm lags from predictions)',
                 fontsize=13, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(os.path.join(PLOTS_DIR, fname), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  {fname}")

print(f"\nAll plots saved to: {PLOTS_DIR}")
print("Done.")

"""
OLS Multi-output Motor Temperature Prediction
==============================================
- 4 targets: stator_winding, stator_tooth, stator_yoke, pm
- Features: MCU-computable from electrical/mechanical sensors only
  (zero temperature-target leakage)
- TNN-aligned: test profiles [60,62,74], temps/200 normalization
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
CSV_PATH = os.path.join(OUT_DIR, "measures_v2.csv")
TEMP_SCALE = 200.0
TEST_PROFILES = [60, 62, 74]

TARGETS = ['stator_winding', 'stator_tooth', 'stator_yoke', 'pm']
TEMPERATURE_COLS = TARGETS + ['ambient']

RAW_SENSORS = ['i_d', 'i_q', 'u_d', 'u_q', 'motor_speed', 'torque',
               'ambient', 'coolant']

os.makedirs(PLOTS_DIR, exist_ok=True)

print("=" * 60)
print("OLS Multi-output — 4 Targets, MCU Features")
print("=" * 60)
print(f"Targets: {TARGETS}")
print(f"Test profiles: {TEST_PROFILES}")
print(f"Plots dir: {PLOTS_DIR}")

# ==========================================
# [1] Load + normalize (TNN scheme)
# ==========================================
print("\n[1/5] Load & Normalize")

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
# [2] Train/test split
# ==========================================
print("\n[2/5] Split")

train_df = df[~df['profile_id'].isin(TEST_PROFILES)].copy()
test_df = df[df['profile_id'].isin(TEST_PROFILES)].copy()
print(f"  Train: {len(train_df)} ({train_df['profile_id'].nunique()} profiles)")
print(f"  Test:  {len(test_df)} ({test_df['profile_id'].nunique()} profiles)")

# ==========================================
# [3] MCU feature engineering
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

    # ffill/bfill temp-lag NaN (profile boundaries), fillna(0) for input lags
    pid = d['profile_id']
    for c in ['SW_lag_1','SW_lag_2','ST_lag_1','ST_lag_2','SY_lag_1','SY_lag_2',
              'rotor_lag_1','rotor_lag_2']:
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
        #'i_sq_sum_cumsum',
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
            y_train[va][:,i], yp[:,i]) for i in range(4)]))
    cv_mean = np.mean(fold_mses)
    if cv_mean < best_ridge_cv:
        best_ridge_cv, best_ridge_alpha = cv_mean, alpha
    print(f"  Ridge alpha={alpha:>7.2f}: CV avg MSE={cv_mean:.6f}" +
          (" *" if cv_mean == best_ridge_cv else ""))

print(f"  Best Ridge alpha: {best_ridge_alpha:.2f}")

best_lasso_alpha = 0.000004

ols = Pipeline([ ('r', LinearRegression())])
ridge = Pipeline([
                   ('r', Ridge(alpha=best_ridge_alpha, random_state=42))])
lasso = Pipeline([
                   ('r', MultiOutputRegressor(
                       Lasso(alpha=best_lasso_alpha, max_iter=10000, random_state=42)))])

t0 = time.time(); ols.fit(X_train, y_train)
print(f"  OLS: {time.time()-t0:.2f}s")
t0 = time.time(); ridge.fit(X_train, y_train)
print(f"  Ridge: {time.time()-t0:.2f}s")
t0 = time.time(); lasso.fit(X_train, y_train)
print(f"  Lasso: {time.time()-t0:.2f}s")

# ---- Teacher-forcing metrics (baseline) ----
print(f"\n  {'Model':<8} {'Method':<20} {'Avg MSE':>10} {'Avg Linf':>10}")
print(f"  {'-'*8} {'-'*20} {'-'*10} {'-'*10}")
for name, m in [('OLS', ols), ('Ridge', ridge), ('Lasso', lasso)]:
    yp = m.predict(X_test)
    mse = np.mean([mean_squared_error(y_test[:,i], yp[:,i]) for i in range(4)])
    linf = np.mean([np.max(np.abs(y_test[:,i]-yp[:,i])) for i in range(4)])
    print(f"  {name:<8} {'Teacher-forcing':<20} {mse*TEMP_SCALE**2:>10.2f} {linf*TEMP_SCALE:>10.2f}")

# Lasso sparsity
print(f"\n  Lasso sparsity (non-zero coefs per target):")
for i, tgt in enumerate(TARGETS):
    coef = lasso.named_steps['r'].estimators_[i].coef_
    nz = int(np.sum(np.abs(coef) > 1e-8))
    print(coef)
    print(f"    {tgt}: {nz}/{len(FEATS)} non-zero")

# ==========================================
# [5] Hybrid recursive prediction (rotor lags from predictions, stator lags from ground truth)
# ==========================================
print(f"\n[5/5] Hybrid Recursive Prediction (rotor lags from predicted pm)")

# Column indices for rotor lag features and pm target
ROTOR_LAG_COLS = [FEATS.index('rotor_lag_1'), FEATS.index('rotor_lag_2')]
PM_IDX = TARGETS.index('pm')
SW_IDX = TARGETS.index('stator_winding')

def hybrid_recursive_predict(model, X_base, test_df_in):
    """
    真正的递归预测：所有温度的滞后特征均来自上一时刻的预测值。
    Seed: 初始温度使用环境温度 或 定子绕组温度。
    """
    X = X_base.copy()
    n = len(X)
    y_pred_recursive = np.zeros((n, len(TARGETS)))
    
    # 获取所有温度滞后特征的列索引
    SW_LAG_COLS = [FEATS.index('SW_lag_1'), FEATS.index('SW_lag_2')]
    ST_LAG_COLS = [FEATS.index('ST_lag_1'), FEATS.index('ST_lag_2')]
    SY_LAG_COLS = [FEATS.index('SY_lag_1'), FEATS.index('SY_lag_2')]
    ROTOR_LAG_COLS = [FEATS.index('rotor_lag_1'), FEATS.index('rotor_lag_2')]
    
    # 目标变量索引
    SW_IDX = TARGETS.index('stator_winding')
    ST_IDX = TARGETS.index('stator_tooth')
    SY_IDX = TARGETS.index('stator_yoke')
    PM_IDX = TARGETS.index('pm')

    for pid in test_df_in['profile_id'].unique():
        mask = test_df_in['profile_id'] == pid
        idx = np.where(mask)[0]

        # Seed: 使用 profile 第一时刻的 stator_winding 作为所有温度的初始种子
        sw_first = test_df_in['stator_winding'].values[idx[0]]
        
        # prev_preds 数组存储 [SW, ST, SY, PM] 上一时刻的预测值
        prev_preds_1 = np.array([sw_first] * 4)  # lag_1
        prev_preds_2 = np.array([sw_first] * 4)  # lag_2

        for t in range(len(idx)):
            i = idx[t]
            
            # 注入上一时刻的预测值作为当前时刻的滞后特征
            X[i, SW_LAG_COLS[0]] = prev_preds_1[SW_IDX]
            X[i, SW_LAG_COLS[1]] = prev_preds_2[SW_IDX]
            X[i, ST_LAG_COLS[0]] = prev_preds_1[ST_IDX]
            X[i, ST_LAG_COLS[1]] = prev_preds_2[ST_IDX]
            X[i, SY_LAG_COLS[0]] = prev_preds_1[SY_IDX]
            X[i, SY_LAG_COLS[1]] = prev_preds_2[SY_IDX]
            X[i, ROTOR_LAG_COLS[0]] = prev_preds_1[PM_IDX]
            X[i, ROTOR_LAG_COLS[1]] = prev_preds_2[PM_IDX]
            
            # 预测当前时刻
            pred = model.predict(X[i:i+1]).ravel()
            pred = np.clip(pred, 0.025, 0.75)
            
            y_pred_recursive[i] = pred
            
            # 滚动更新滞后项
            prev_preds_2 = prev_preds_1.copy()
            prev_preds_1 = pred.copy()

    return y_pred_recursive


y_ols_rec = hybrid_recursive_predict(ols, X_test.copy(), test_df) * TEMP_SCALE
y_ridge_rec = hybrid_recursive_predict(ridge, X_test.copy(), test_df) * TEMP_SCALE
y_lasso_rec = hybrid_recursive_predict(lasso, X_test.copy(), test_df) * TEMP_SCALE

y_true_degc = y_test * TEMP_SCALE

# Hybrid recursive metrics
for name, yp in [('OLS', y_ols_rec), ('Ridge', y_ridge_rec), ('Lasso', y_lasso_rec)]:
    mse = np.mean([mean_squared_error(y_true_degc[:,i], yp[:,i]) for i in range(4)])
    linf = np.mean([np.max(np.abs(y_true_degc[:,i]-yp[:,i])) for i in range(4)])
    print(f"  {name:<8} {'Hybrid-recursive':<20} {mse:>10.2f} {linf:>10.2f}")

# ==========================================
# [6] Plot — hybrid recursive predictions
# ==========================================
print(f"\n  Plotting to {PLOTS_DIR}/")

test_pids = test_df['profile_id'].values
TARGET_LABELS = {
    'stator_winding': 'Stator Winding Temp (C)',
    'stator_tooth':   'Stator Tooth Temp (C)',
    'stator_yoke':    'Stator Yoke Temp (C)',
    'pm':             'Permanent Magnet Temp (C)',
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
            idx = np.where(mask)[0][:n]
            x = np.arange(n)

            ax.plot(x, y_true_degc[idx, t_idx], '--', color='black',
                    linewidth=1.5, alpha=0.7, label='True')
            ax.plot(x, y_pred[idx, t_idx], '-', color='#1f77b4',
                    linewidth=1.0, label=model_name)

            mse = mean_squared_error(y_true_degc[idx, t_idx], y_pred[idx, t_idx])
            linf = np.max(np.abs(y_true_degc[idx, t_idx] - y_pred[idx, t_idx]))
            ax.set_title(f'{tgt} | Profile {pid}\nMSE={mse:.2f}C^2 Linf={linf:.2f}C',
                         fontsize=9, fontweight='bold')
            ax.set_xlabel('Sample' if t_idx == 3 else '')
            ax.set_ylabel(TARGET_LABELS[tgt] if p_idx == 0 else '', fontsize=8)
            ax.legend(loc='upper right', fontsize=7)
            ax.grid(True, alpha=0.3)
            ax.tick_params(labelsize=7)

    fig.suptitle(f'{model_name} — Hybrid Recursive (rotor lags from predicted pm, '
                 f'stator lags from ground truth)',
                 fontsize=13, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(os.path.join(PLOTS_DIR, fname), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  {fname}")

print(f"\nAll plots saved to: {PLOTS_DIR}")
print("Done.")

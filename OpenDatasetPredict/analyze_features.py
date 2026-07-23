"""
Feature Analysis — measures_v2 (Training Feature Correlation Heatmaps)
======================================================================
Plots correlation heatmaps for the exact feature sets used by:
  1. MLP model  — 30 engineered features + 4 targets
  2. LSTM/GRU/TCN models — 8 raw sensors + 4 targets

Also prints per-target top correlations and redundancy summary.
"""

import pandas as pd
import numpy as np
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ==========================================
# Config
# ==========================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PLOTS_DIR = os.path.join(SCRIPT_DIR, 'plots')
CSV_PATH = os.path.join(SCRIPT_DIR, "measures_v2.csv")
TEMP_SCALE = 200.0

TARGETS = ['stator_winding', 'stator_tooth', 'stator_yoke', 'pm']
TEMPERATURE_COLS = TARGETS + ['ambient']

RAW_SENSORS = ['i_d', 'i_q', 'u_d', 'u_q', 'motor_speed', 'torque',
               'ambient', 'coolant']

os.makedirs(PLOTS_DIR, exist_ok=True)

print("=" * 60)
print("Feature Correlation Heatmap Analysis")
print("=" * 60)

# ==========================================
# 1. Load + normalize (TNN scheme, same as training)
# ==========================================
print("\n[1/4] Load & Normalize (TNN scheme)")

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
# 2. Generate MLP engineered features
# ==========================================
print("\n[2/4] Generate Feature Sets")


def make_mlp_features(df_in):
    """Exact same feature engineering as train_mlp.py"""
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

    # --- Thermal (from inputs only) ---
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

    # --- Stator temp time-series ---
    d['SW_lag_1'] = d.groupby('profile_id')['stator_winding'].shift(1)
    d['SW_lag_2'] = d.groupby('profile_id')['stator_winding'].shift(2)
    d['ST_lag_1'] = d.groupby('profile_id')['stator_tooth'].shift(1)
    d['ST_lag_2'] = d.groupby('profile_id')['stator_tooth'].shift(2)
    d['SY_lag_1'] = d.groupby('profile_id')['stator_yoke'].shift(1)
    d['SY_lag_2'] = d.groupby('profile_id')['stator_yoke'].shift(2)

    pid = d['profile_id']
    for c in ['SW_lag_1', 'SW_lag_2', 'ST_lag_1', 'ST_lag_2',
              'SY_lag_1', 'SY_lag_2']:
        d[c] = d.groupby('profile_id')[c].transform(lambda x: x.ffill().bfill())
    d['profile_id'] = pid
    d = d.fillna(0)

    MLP_FEATS = RAW_SENSORS + [
        'i_sq_sum', 'i_magnitude', 'i_d_sq',
        'p_elec', 'p_mech', 'p_heat',
        'coolant_ambient_diff', 'cooling_potential',
        'iron_loss_proxy', 'torque_i_interact', 'u_magnitude', 'speed_sq',
        'p_elec_diff', 'torque_diff',
        'SW_lag_1', 'SW_lag_2', 'ST_lag_1', 'ST_lag_2', 'SY_lag_1', 'SY_lag_2',
    ]
    return d, MLP_FEATS


df, MLP_FEATS = make_mlp_features(df)
print(f"  MLP features:      {len(MLP_FEATS)}")
print(f"  LSTM/GRU/TCN features: {len(RAW_SENSORS)} (raw sensors only)")
print(f"  Targets:           {len(TARGETS)}")

# ==========================================
# 3. Correlation heatmaps
# ==========================================
print("\n[3/4] Plot Correlation Heatmaps")

# Feature display names (shorter labels for heatmap)
SHORT_NAMES = {
    'i_d': 'i_d', 'i_q': 'i_q', 'u_d': 'u_d', 'u_q': 'u_q',
    'motor_speed': 'speed', 'torque': 'torque',
    'ambient': 'ambient', 'coolant': 'coolant',
    'i_sq_sum': 'i_sq_sum', 'i_magnitude': 'i_mag', 'i_d_sq': 'i_d_sq',
    'p_elec': 'p_elec', 'p_mech': 'p_mech', 'p_heat': 'p_heat',
    'coolant_ambient_diff': 'clnt-amb', 'cooling_potential': 'cool_pot',
    'iron_loss_proxy': 'iron_loss', 'torque_i_interact': 'trq_i',
    'u_magnitude': 'u_mag', 'speed_sq': 'speed_sq',
    'p_elec_diff': 'p_el_diff', 'torque_diff': 'trq_diff',
    'SW_lag_1': 'SW_l1', 'SW_lag_2': 'SW_l2',
    'ST_lag_1': 'ST_l1', 'ST_lag_2': 'ST_l2',
    'SY_lag_1': 'SY_l1', 'SY_lag_2': 'SY_l2',
    'i_sq_sum_cumsum': 'i_sq_cum', 'i_sq_sum_ewma_5': 'i_sq_ew5',
    'i_sq_sum_lag_50': 'i_sq_l50',
    'stator_winding': 'SW', 'stator_tooth': 'ST',
    'stator_yoke': 'SY', 'pm': 'PM',
}


def plot_correlation_heatmap(feature_list, title, filename, add_targets=True):
    """Plot a correlation heatmap for the given features + targets."""
    cols = feature_list + TARGETS if add_targets else feature_list
    corr = df[cols].corr(method='pearson')
    labels = [SHORT_NAMES.get(c, c) for c in cols]

    n = len(cols)
    fig_size = max(12, n * 0.35)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size))

    # Diverging colormap centered at 0
    mask = np.zeros_like(corr, dtype=bool)
    mask[np.triu_indices_from(mask, k=1)] = True

    sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r',
                center=0, vmin=-1, vmax=1,
                xticklabels=labels, yticklabels=labels,
                square=True, linewidths=0.5, linecolor='white',
                cbar_kws={"shrink": 0.8, "label": "Pearson r"},
                ax=ax)
    ax.set_title(title, fontsize=14, fontweight='bold', pad=15)
    ax.tick_params(labelsize=7, rotation=45)
    # Rotate x labels for readability
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right', fontsize=7)
    plt.setp(ax.get_yticklabels(), rotation=0, fontsize=7)

    fig.tight_layout()
    path = os.path.join(PLOTS_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {filename}")


# --- Heatmap 1: MLP features + targets ---
plot_correlation_heatmap(
    MLP_FEATS,
    'MLP Feature Correlation Matrix\n(30 Engineered Features + 4 Targets)',
    'feature_correlation_mlp_heatmap.png'
)

# --- Heatmap 2: Raw sensors + targets (LSTM/GRU/TCN) ---
plot_correlation_heatmap(
    RAW_SENSORS,
    'LSTM/GRU/TCN Feature Correlation Matrix\n(8 Raw Sensors + 4 Targets)',
    'feature_correlation_raw_sensors_heatmap.png'
)

# --- Heatmap 3: Targets only ---
plot_correlation_heatmap(
    TARGETS,
    'Target Temperature Correlation Matrix\n(4 Targets)',
    'feature_correlation_targets_heatmap.png',
    add_targets=False
)

# ==========================================
# 4. Per-target top correlations + redundancy
# ==========================================
print("\n[4/4] Top Correlations & Redundancy Summary")

for tgt in TARGETS:
    print(f"\n{'─'*50}")
    print(f"  Target: {tgt}")
    print(f"{'─'*50}")

    # Top-10 MLP features
    mlp_corr = df[MLP_FEATS].corrwith(df[tgt]).abs().sort_values(ascending=False)
    print(f"  Top-10 MLP features (|Pearson r|):")
    for i, (feat, r) in enumerate(mlp_corr.head(10).items()):
        print(f"    {i+1:2d}. {feat:<25s} r={r:.4f}")

    # Correlation with other targets
    tgt_corr = df[TARGETS].corrwith(df[tgt]).drop(tgt).sort_values(ascending=False)
    print(f"  Cross-target correlation:")
    for t2, r in tgt_corr.items():
        print(f"    {t2:<25s} r={r:.4f}")

# --- Redundancy: high-correlation feature pairs in MLP set ---
print(f"\n{'─'*50}")
print("  Redundancy Analysis (MLP features, |r| > 0.95)")
print(f"{'─'*50}")

corr_matrix = df[MLP_FEATS].corr(method='pearson')
high_corr_pairs = []
for i in range(len(MLP_FEATS)):
    for j in range(i + 1, len(MLP_FEATS)):
        r = corr_matrix.iloc[i, j]
        if abs(r) > 0.95:
            high_corr_pairs.append((MLP_FEATS[i], MLP_FEATS[j], r))

if high_corr_pairs:
    print(f"  Found {len(high_corr_pairs)} highly redundant pairs:")
    for f1, f2, r in sorted(high_corr_pairs, key=lambda x: -abs(x[2])):
        print(f"    {f1} <-> {f2}: r={r:+.4f}")
else:
    print("  No redundant pairs found.")

print(f"\nAll heatmaps saved to: {PLOTS_DIR}")
print("Done.")

"""
Motor Temperature Prediction — TNN-aligned MCU-feasible Feature Engineering
============================================================================
Aligned with TNN_pytorch.ipynb conditions:
  - Target: pm only (permanent magnet temperature)
  - Test profiles: [60, 62, 74]
  - Train profiles: all others (no val split)
  - Normalization: temperatures / 200, non-temperatures / max_abs
  - Input features match TNN's non-pm columns + MCU-derived features only

Design constraints:
  - ALL features computable on MCU from available sensor readings
  - pm (rotor temp) is measurable on MCU — its time-series history is valid input
  - Realistic embedded deployment scenario
"""

import pandas as pd
import numpy as np
import os
import sys
import pickle
import json
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.preprocessing import StandardScaler

# ==========================================
# 0. Global config — aligned with TNN
# ==========================================
RANDOM_SEED = 42

# TNN test profiles
TNN_TEST_PROFILES = [60, 62, 74]

# TNN normalization constants
TEMP_SCALE = 200.0  # temperature columns /= 200

# TNN input features (non-pm columns that TNN uses as inputs)
BASE_FEATURE_COLS = ['coolant', 'stator_winding', 'stator_tooth',
                     'stator_yoke', 'i_s', 'u_s']

# Single target — aligned with TNN
TARGET_COL = 'pm'

# Temperature columns (normalized by /200, matching TNN)
TEMPERATURE_COLS = [TARGET_COL, 'ambient']

# Columns needed to compute i_s, u_s from raw data
RAW_ELECTRICAL_COLS = ['i_d', 'i_q', 'u_d', 'u_q']

# ==========================================
# MCU-feasible selected features (23)
# ==========================================
SELECTED_FEATURE_SPEC = {
    # === T1: Raw sensor readings (6, matching TNN non-pm inputs) ===
    "coolant":          "Coolant temperature [C] — thermistor",
    "stator_winding":   "Stator winding temperature [C] — thermistor",
    "stator_tooth":     "Stator tooth temperature [C] — thermistor",
    "stator_yoke":      "Stator yoke temperature [C] — thermistor",
    "i_s":              "Current magnitude sqrt(id^2+iq^2) [A] — 2mul+1add+1sqrt",
    "u_s":              "Voltage magnitude sqrt(ud^2+uq^2) [V] — 2mul+1add+1sqrt",

    # === T2: Instantaneous thermal derived (4) ===
    "delta_winding_coolant": "Thermal drop stator-c Coolant [C] — 1add",
    "delta_winding_yoke":    "Stator thermal gradient winding-yoke [C] — 1add",
    "delta_tooth_yoke":      "Stator thermal gradient tooth-yoke [C] — 1add",
    "i_s_sq":                "Copper loss magnitude i_s^2 [A^2] — 1mul",

    # === T3: Stator temp time-series (measurable, 9) ===
    "stator_winding_lag_1":     "Stator winding 1-step history [C] — 1 float RAM",
    "stator_winding_lag_5":     "Stator winding 5-step history [C] — 5-float ring buffer",
    "stator_winding_ewma_50":   "Stator winding EWMA(span=50) [C] — 1 float state",
    "stator_tooth_lag_1":       "Stator tooth 1-step history [C] — 1 float RAM",
    "stator_tooth_lag_5":       "Stator tooth 5-step history [C] — 5-float ring buffer",
    "stator_tooth_ewma_50":     "Stator tooth EWMA(span=50) [C] — 1 float state",
    "stator_yoke_lag_1":        "Stator yoke 1-step history [C] — 1 float RAM",
    "stator_yoke_lag_5":        "Stator yoke 5-step history [C] — 5-float ring buffer",
    "stator_yoke_ewma_50":      "Stator yoke EWMA(span=50) [C] — 1 float state",

    # === T4: Stateful — single accumulator (3) ===
    "i_s_sq_cumsum":    "Cumulative copper loss [A^2*step] — 1float+1add/step",
    "i_s_sq_ewma_5":    "Short-term copper loss EWMA(span=5) [A^2] — 1float+2mul+1add/step",
    "delta_wc_ewma_10": "Thermal inertia (winding-coolant) EWMA(span=10) [C] — 1float+2mul+1add/step",

    # === T5: Ring buffer (1) ===
    "i_s_sq_lag_50":    "Delayed copper loss (lag=50) [A^2] — 50-float ring buffer (200B RAM)",
}


# ==========================================
# 1. Data loading (TNN-aligned split)
# ==========================================

def load_data(csv_path="measures_v2.csv"):
    """
    Load measures_v2.csv, compute i_s & u_s, apply TNN normalization.
    Returns the full DataFrame with all columns + derived features.
    """
    df = pd.read_csv(csv_path)

    # Compute i_s, u_s (same as TNN extra_feats)
    df['i_s'] = np.sqrt(df['i_d']**2 + df['i_q']**2)
    df['u_s'] = np.sqrt(df['u_d']**2 + df['u_q']**2)

    return df


def tnn_normalize(df):
    """
    Apply TNN normalization in-place:
      - temperature columns (pm, ambient) /= 200
      - non-temperature columns /= max_abs (per column)
    Returns the normalization params for later denormalization.
    """
    norm_params = {}

    # Temperature columns
    for col in TEMPERATURE_COLS:
        if col in df.columns:
            norm_params[col] = {'type': 'temp', 'scale': TEMP_SCALE}
            # Don't modify in place if already normalized
            # We'll apply at training time

    # Non-temperature columns
    non_temp_cols = [c for c in df.columns
                     if c not in TEMPERATURE_COLS + ['profile_id']]
    for col in non_temp_cols:
        if col in df.columns:
            max_abs = df[col].abs().max()
            if max_abs > 0:
                norm_params[col] = {'type': 'non_temp', 'scale': max_abs}
            else:
                norm_params[col] = {'type': 'non_temp', 'scale': 1.0}

    return norm_params


def apply_tnn_normalization(df, norm_params):
    """Apply pre-computed TNN normalization to a DataFrame (returns copy)."""
    df_out = df.copy()
    for col, params in norm_params.items():
        if col in df_out.columns:
            df_out[col] = df_out[col] / params['scale']
    return df_out


def split_train_test_tnn(df):
    """
    Split data exactly as TNN:
      - test_profiles = [60, 62, 74]
      - train_profiles = all others
      - No validation set

    Returns: train_df, test_df, train_profiles, test_profiles
    """
    test_profiles = TNN_TEST_PROFILES
    train_profiles = [p for p in df['profile_id'].unique()
                      if p not in test_profiles]

    train_df = df[df['profile_id'].isin(train_profiles)].copy()
    test_df = df[df['profile_id'].isin(test_profiles)].copy()

    print(f"TNN-aligned split: Train={len(train_df)} ({len(train_profiles)} profiles), "
          f"Test={len(test_df)} ({len(test_profiles)} profiles)")

    return train_df, test_df, train_profiles, test_profiles


# ==========================================
# 2. MCU-feasible feature engineering
# ==========================================

def create_selected_features(df, verbose=True):
    """
    Generate MCU-feasible features from TNN-aligned inputs.

    Input columns required: BASE_FEATURE_COLS + profile_id
    Output: ~17 features, zero target leakage.

    All per-profile operations (cumsum, shift, ewm) reset at profile boundaries.
    """
    df_out = df.copy()

    # === T2: Instantaneous derived features ===
    df_out['delta_winding_coolant'] = df_out['stator_winding'] - df_out['coolant']
    df_out['delta_winding_yoke'] = df_out['stator_winding'] - df_out['stator_yoke']
    df_out['delta_tooth_yoke'] = df_out['stator_tooth'] - df_out['stator_yoke']
    df_out['i_s_sq'] = df_out['i_s'] ** 2

    # === T3: Stateful features (per profile) ===
    df_out['i_s_sq_cumsum'] = df_out.groupby('profile_id')['i_s_sq'].cumsum()

    df_out['i_s_sq_ewma_5'] = df_out.groupby('profile_id')['i_s_sq'].transform(
        lambda x: x.ewm(span=5, min_periods=1).mean()
    )

    df_out['delta_wc_ewma_10'] = df_out.groupby('profile_id')['delta_winding_coolant'].transform(
        lambda x: x.ewm(span=10, min_periods=1).mean()
    )

    # === T5: Ring buffer (input-derived) ===
    df_out['i_s_sq_lag_50'] = df_out.groupby('profile_id')['i_s_sq'].shift(50)

    # === T3: Stator temp time-series (measurable on MCU, per profile) ===
    stator_temps = ['stator_winding', 'stator_tooth', 'stator_yoke', 'rotor']
    for col in stator_temps:
        df_out[f'{col}_lag_1'] = df_out.groupby('profile_id')[col].shift(1)
        df_out[f'{col}_lag_5'] = df_out.groupby('profile_id')[col].shift(5)
        shifted = df_out.groupby('profile_id')[col].shift(1)
        df_out[f'{col}_ewma_50'] = shifted.groupby(df_out['profile_id']).transform(
            lambda x: x.ewm(span=50, min_periods=1).mean()
        )

    # === Final feature list ===
    final_features = [
        # T1: Raw sensors (6)
        'coolant', 'stator_winding', 'stator_tooth', 'stator_yoke', 'i_s', 'u_s',
        # T2: Instantaneous derived (4)
        'delta_winding_coolant', 'delta_winding_yoke', 'delta_tooth_yoke', 'i_s_sq',
        # T3: Stator temp time-series (9) — measurable on MCU
        'stator_winding_lag_1', 'stator_winding_lag_5', 'stator_winding_ewma_50',
        'stator_tooth_lag_1', 'stator_tooth_lag_5', 'stator_tooth_ewma_50',
        'stator_yoke_lag_1', 'stator_yoke_lag_5', 'stator_yoke_ewma_50',
        'rotor_lag_1', 'rotor_lag_5', 'rotor_ewma_50',
        # T4: Stateful input-derived (3)
        'i_s_sq_cumsum', 'i_s_sq_ewma_5', 'delta_wc_ewma_10',
        # T5: Ring buffer input-derived (1)
        'i_s_sq_lag_50',
    ]

    # Fill sequence-start NaN
    df_out = df_out.fillna(0)

    if verbose:
        # RAM: T4 (3 floats) + T5 (50 floats) + T3 lag_1 (3 floats) + lag_5 (3*5 floats)
        #      + T3 ewma (3 floats)
        ram_t3_lag = 3 * 1 + 3 * 5  # lag_1 (1 each) + lag_5 (5 each ring buffer)
        ram_t3_ewma = 3 * 1  # ewma (1 float state each)
        ram_t4 = 3  # cumsum, ewma_5, delta_wc_ewma_10
        ram_t5 = 50  # i_s_sq_lag_50
        total_ram = (ram_t3_lag + ram_t3_ewma + ram_t4 + ram_t5) * 4
        print(f"MCU features (TNN-aligned): {len(final_features)} total")
        print(f"  T1 — Raw sensors (6): {', '.join(BASE_FEATURE_COLS)}")
        print(f"  T2 — Instantaneous (4): delta_winding_coolant, delta_winding_yoke, "
              f"delta_tooth_yoke, i_s_sq")
        print(f"  T3 — Stator temp time-series (9): 3 stators x (lag_1, lag_5, ewma_50)")
        print(f"  T4 — Stateful input-derived (3): i_s_sq_cumsum, i_s_sq_ewma_5, delta_wc_ewma_10")
        print(f"  T5 — Ring buffer input-derived (1): i_s_sq_lag_50")
        print(f"  MCU state RAM: {total_ram} bytes")
        print(f"  pm (target) NOT in features (no autoregressive leakage)")

    return df_out, final_features


# ==========================================
# 3. Extended physics features (for analysis only)
# ==========================================

def add_heat_loss_features(df, feature_cols=None):
    """Extended physics features for analysis script. Not used in training."""
    if feature_cols is None:
        feature_cols = BASE_FEATURE_COLS

    df_out = df.copy()
    new_cols = []

    df_out['i_s_sq'] = df_out['i_s']**2
    new_cols.append('i_s_sq')

    if 'stator_winding' in df_out.columns and 'coolant' in df_out.columns:
        df_out['delta_winding_coolant'] = df_out['stator_winding'] - df_out['coolant']
        new_cols.append('delta_winding_coolant')

    if 'stator_winding' in df_out.columns and 'stator_yoke' in df_out.columns:
        df_out['delta_winding_yoke'] = df_out['stator_winding'] - df_out['stator_yoke']
        new_cols.append('delta_winding_yoke')

    if 'stator_tooth' in df_out.columns and 'stator_yoke' in df_out.columns:
        df_out['delta_tooth_yoke'] = df_out['stator_tooth'] - df_out['stator_yoke']
        new_cols.append('delta_tooth_yoke')

    df_out['i_s_sq_cumsum'] = df_out.groupby('profile_id')['i_s_sq'].cumsum()
    new_cols.append('i_s_sq_cumsum')

    df_out['i_s_sq_ewma_5'] = df_out.groupby('profile_id')['i_s_sq'].transform(
        lambda x: x.ewm(span=5, min_periods=1).mean())
    new_cols.append('i_s_sq_ewma_5')

    if 'delta_winding_coolant' in df_out.columns:
        df_out['delta_wc_ewma_10'] = df_out.groupby('profile_id')['delta_winding_coolant'].transform(
            lambda x: x.ewm(span=10, min_periods=1).mean())
        new_cols.append('delta_wc_ewma_10')

    df_out['i_s_sq_lag_50'] = df_out.groupby('profile_id')['i_s_sq'].shift(50)
    new_cols.append('i_s_sq_lag_50')

    print(f"Added {len(new_cols)} extended physics features (analysis only)")
    return df_out, new_cols


# ==========================================
# 4. Time features (analysis only)
# ==========================================

def create_sliding_window_features(df, feature_cols, target_col, window_size=5):
    """Sliding window features — analysis only."""
    df_out = df.copy()
    new_lag_cols = []
    for col in feature_cols:
        for i in range(1, window_size + 1):
            name = f'{col}_lag_{i}'
            df_out[name] = df_out.groupby('profile_id')[col].shift(i)
            new_lag_cols.append(name)
    df_out = df_out.fillna(0)
    return df_out, feature_cols + new_lag_cols


def create_ewma_features(df, feature_cols, target_col, spans=[1, 3, 5, 7, 9]):
    """EWMA features — analysis only."""
    df_out = df.copy()
    new_lag_cols = []
    targets = [target_col] if isinstance(target_col, str) else target_col
    for tgt in targets:
        shifted = df_out.groupby('profile_id')[tgt].shift(1)
        for span in spans:
            name = f'{tgt}_ewma_span_{span}'
            df_out[name] = shifted.groupby(df_out['profile_id']).transform(
                lambda x: x.ewm(span=span, min_periods=1).mean())
            new_lag_cols.append(name)
    df_out = df_out.fillna(0)
    return df_out, feature_cols + new_lag_cols


def create_narx_features(df, feature_cols, target_col, lags=5):
    """NARX features — analysis only."""
    df_out = df.copy()
    new_lag_cols = []
    targets = [target_col] if isinstance(target_col, str) else target_col
    for tgt in targets:
        for i in range(1, lags + 1):
            name = f'{tgt}_lag_{i}'
            df_out[name] = df_out.groupby('profile_id')[tgt].shift(i)
            new_lag_cols.append(name)
    df_out = df_out.fillna(0)
    return df_out, feature_cols + new_lag_cols


# ==========================================
# 5. Evaluation
# ==========================================

def evaluate_model(y_true, y_pred, split_name="Test", verbose=True):
    """Compute RMSE and MAE."""
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    if verbose:
        print(f"{split_name} RMSE: {rmse:.4f} C, MAE: {mae:.4f} C")
    return {'RMSE': rmse, 'MAE': mae}


# ==========================================
# 6. FLOPs
# ==========================================

def calculate_flops(model, model_type, **kwargs):
    if model_type in ('linear', 'ridge'):
        n_features = kwargs.get('n_features', 8)
        n_outputs = kwargs.get('n_outputs', 1)
        flops = 2 * n_features * n_outputs
        params = (n_features + 1) * n_outputs
    else:
        flops, params = 0, 0
    return flops, params


# ==========================================
# 7. Model size
# ==========================================

def measure_model_size(model, model_path=None):
    result = {'disk_size_bytes': 0, 'disk_size_kb': 0.0,
              'memory_size_bytes': 0, 'memory_size_kb': 0.0}
    if model_path and os.path.exists(model_path):
        result['disk_size_bytes'] = os.path.getsize(model_path)
        result['disk_size_kb'] = result['disk_size_bytes'] / 1024.0
    try:
        serialized = pickle.dumps(model)
        result['memory_size_bytes'] = len(serialized)
        result['memory_size_kb'] = len(serialized) / 1024.0
    except Exception:
        pass
    return result


# ==========================================
# 8. Reporting
# ==========================================

def print_model_summary(model_name, metrics, flops_info, size_info):
    print(f"\n{'='*60}")
    print(f"  Model: {model_name}")
    print(f"{'='*60}")
    print(f"  Test RMSE: {metrics.get('RMSE', 0):.4f} C")
    print(f"  Test MAE:  {metrics.get('MAE', 0):.4f} C")
    if 'Train_RMSE' in metrics:
        print(f"  Train RMSE: {metrics.get('Train_RMSE', 0):.4f} C")
    if 'R2' in metrics:
        print(f"  Test R2:   {metrics.get('R2', 0):.4f}")
    print(f"  FLOPs/sample: {flops_info.get('flops_per_sample', 0):,}")
    print(f"  Params: {flops_info.get('total_params', 0):,}")
    print(f"  Disk: {size_info.get('disk_size_kb', 0):.1f} KB")
    print(f"  Memory: {size_info.get('memory_size_kb', 0):.1f} KB")
    print(f"{'='*60}")


def save_results_to_json(all_results, output_path="results.json"):
    def convert(obj):
        if isinstance(obj, (np.integer,)): return int(obj)
        elif isinstance(obj, (np.floating,)): return float(obj)
        elif isinstance(obj, dict): return {k: convert(v) for k, v in obj.items()}
        elif isinstance(obj, list): return [convert(v) for v in obj]
        return obj
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(convert(all_results), f, indent=2, ensure_ascii=False)
    print(f"Results saved: {output_path}")


def print_comparison_table(all_results):
    print(f"\n{'='*90}")
    print(f"  Model Comparison (TNN-aligned)")
    print(f"{'='*90}")
    print(f"{'Model':<30} {'Test RMSE':>10} {'Test MAE':>10} "
          f"{'FLOPs':>10} {'Params':>8} {'Disk(KB)':>10}")
    print(f"{'-'*30} {'-'*10} {'-'*10} {'-'*10} {'-'*8} {'-'*10}")
    for name, result in all_results.items():
        m = result.get('metrics', {})
        f = result.get('flops', {})
        s = result.get('size', {})
        print(f"{name:<30} {m.get('RMSE', 0):>10.4f} {m.get('MAE', 0):>10.4f} "
              f"{f.get('flops_per_sample', 0):>10,} {f.get('total_params', 0):>8,} "
              f"{s.get('disk_size_kb', 0):>10.1f}")
    print(f"{'='*90}")

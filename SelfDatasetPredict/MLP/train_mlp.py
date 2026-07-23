"""
MLP (多层感知器) 电机温度预测模型
==================================
特征: 原始特征 + 热损失物理特征 + 时间特征 (EWMA + NARX)
算法: sklearn MLPRegressor
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import pickle
import json
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt
from feature_engineering import (
    load_and_split_data, add_heat_loss_features,
    create_ewma_features, create_narx_features,create_selected_features,
    evaluate_model, calculate_flops, measure_model_size,
    print_model_summary, save_results_to_json,
    BASE_FEATURE_COLS, TARGET_COL
)

# ==========================================
# 1. 数据加载与划分
# ==========================================
print("=" * 60)
print("MLP 模型训练")
print("=" * 60)

csv_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ipmsm_torque_dq_dataset.csv")
train_df, val_df, test_df, train_ids, val_ids, test_ids = load_and_split_data(csv_path)

# ==========================================
# 2. 特征工程 (与 OLS 完全一致)
# ==========================================

# 2a. 热损失物理特征
print("\n--- 添加热损失物理特征 ---")
# train_df, phys_cols = add_heat_loss_features(train_df, BASE_FEATURE_COLS)
# val_df, _ = add_heat_loss_features(val_df, BASE_FEATURE_COLS)
# test_df, _ = add_heat_loss_features(test_df, BASE_FEATURE_COLS)
train_final, final_feature_cols = create_selected_features(train_df)
val_final, _ = create_selected_features(val_df, verbose=False)
test_final, _ = create_selected_features(test_df, verbose=False)

# extended_cols = BASE_FEATURE_COLS + phys_cols

# # 2b. EWMA 时间特征
# print("\n--- 添加 EWMA 时间特征 ---")
# train_ewma, ewma_full_cols = create_ewma_features(train_df, extended_cols, TARGET_COL, spans=[1, 3, 5, 7, 9])
# val_ewma, _ = create_ewma_features(val_df, extended_cols, TARGET_COL, spans=[1, 3, 5, 7, 9])
# test_ewma, _ = create_ewma_features(test_df, extended_cols, TARGET_COL, spans=[1, 3, 5, 7, 9])

# # 2c. NARX 时间特征
# print("\n--- 添加 NARX 时间特征 ---")
# train_final, final_feature_cols = create_narx_features(train_ewma, ewma_full_cols, TARGET_COL, lags=5)
# val_final, _ = create_narx_features(val_ewma, ewma_full_cols, TARGET_COL, lags=5)
# test_final, _ = create_narx_features(test_ewma, ewma_full_cols, TARGET_COL, lags=5)

# ==========================================
# 3. 准备训练数据 (MLP 单目标: 预测 Trotor)
# ==========================================
X_train = train_final[final_feature_cols].values.astype(np.float32)
y_train = train_final['Trotor'].values.astype(np.float32)
X_val = val_final[final_feature_cols].values.astype(np.float32)
y_val = val_final['Trotor'].values.astype(np.float32)
X_test = test_final[final_feature_cols].values.astype(np.float32)
y_test = test_final['Trotor'].values.astype(np.float32)

n_features = len(final_feature_cols)
print(f"\n最终特征维度: {n_features}")

# ==========================================
# 4. MLP 模型配置
# ==========================================
# 使用多种网络结构, 在验证集上选择最优
mlp_configs = [
    {
        'name': 'MLP-Small',
        'hidden_layer_sizes': (128, 32),
        'alpha': 0.001,
        'learning_rate_init': 0.001,
    },
    {
        'name': 'MLP-Medium',
        'hidden_layer_sizes': (256, 64),
        'alpha': 0.001,
        'learning_rate_init': 0.001,
    },
    {
        'name': 'MLP-Large',
        'hidden_layer_sizes': (256, 128, 32),
        'alpha': 0.0005,
        'learning_rate_init': 0.001,
    },
    {
        'name': 'MLP-Deep',
        'hidden_layer_sizes': (128, 64, 32, 16),
        'alpha': 0.0005,
        'learning_rate_init': 0.001,
    },
]

best_model = None
best_config = None
best_val_rmse = float('inf')

print("\n--- MLP 结构搜索 ---")
for config in mlp_configs:
    name = config['name']
    print(f"\n训练 {name}: hidden={config['hidden_layer_sizes']}, alpha={config['alpha']}")

    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('regressor', MLPRegressor(
            hidden_layer_sizes=config['hidden_layer_sizes'],
            activation='relu',
            solver='adam',
            alpha=config['alpha'],
            batch_size='auto',
            learning_rate='adaptive',
            learning_rate_init=config['learning_rate_init'],
            max_iter=1500,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=30,
            random_state=42,
            verbose=False
        ))
    ])

    pipeline.fit(X_train, y_train)

    y_val_pred = pipeline.predict(X_val)
    val_rmse = np.sqrt(mean_squared_error(y_val, y_val_pred))
    y_test_pred = pipeline.predict(X_test)
    test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
    test_mae = mean_absolute_error(y_test, y_test_pred)

    print(f"  Val RMSE: {val_rmse:.4f}, Test RMSE: {test_rmse:.4f}")

    if val_rmse < best_val_rmse:
        best_val_rmse = val_rmse
        best_model = pipeline
        best_config = config

print(f"\n最佳 MLP 结构: {best_config['name']} (Val RMSE={best_val_rmse:.4f})")

# ==========================================
# 5. 模型评估
# ==========================================
print("\n--- 最终模型评估 ---")

y_pred_train = best_model.predict(X_train)
y_pred_val = best_model.predict(X_val)
y_pred_test = best_model.predict(X_test)

mlp_metrics = {
    'Train_RMSE': np.sqrt(mean_squared_error(y_train, y_pred_train)),
    'Val_RMSE': np.sqrt(mean_squared_error(y_val, y_pred_val)),
    'RMSE': np.sqrt(mean_squared_error(y_test, y_pred_test)),
    'MAE': mean_absolute_error(y_test, y_pred_test),
}
evaluate_model(y_test, y_pred_test, "Test")

# ==========================================
# 6. FLOPs 与模型大小
# ==========================================
hidden_sizes = list(best_config['hidden_layer_sizes'])
layer_sizes = [n_features] + hidden_sizes + [1]  # [input, hidden..., output]
flops_per_sample, total_params = calculate_flops(None, 'mlp', layer_sizes=layer_sizes)

# 保存模型
model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'mlp_model.pkl')

size_info = measure_model_size(best_model, model_path)

# ==========================================
# 7. 输出结果
# ==========================================
flops_info = {
    'flops_per_sample': flops_per_sample,
    'total_params': total_params,
    'layer_sizes': layer_sizes,
    'architecture': best_config['name'],
}

print_model_summary("MLP (Multi-Layer Perceptron)", mlp_metrics, flops_info, size_info)

results = {
    'mlp': {
        'model_type': 'MLPRegressor',
        'architecture': best_config['name'],
        'hidden_layers': hidden_sizes,
        'layer_sizes': layer_sizes,
        'n_features': n_features,
        'metrics': mlp_metrics,
        'flops': flops_info,
        'size': size_info,
    }
}

def plot_prediction_results(y_true, y_pred, model_name, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    plt.suptitle(f'{model_name} Test Set Prediction Results', fontsize=16, y=0.98)

    axes[0, 0].plot(y_true, label='Ground Truth', color='green', linestyle='--', linewidth=1.5)
    axes[0, 0].plot(y_pred, label='Prediction', color='blue', linewidth=1.5)
    axes[0, 0].set_xlabel('Sample Index')
    axes[0, 0].set_ylabel('Rotor Temperature (°C)')
    axes[0, 0].set_title('Ground Truth vs Prediction')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].scatter(y_true, y_pred, alpha=0.6, s=20)
    axes[0, 1].plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', linewidth=2)
    axes[0, 1].set_xlabel('Ground Truth (°C)')
    axes[0, 1].set_ylabel('Prediction (°C)')
    axes[0, 1].set_title('Scatter Plot: Ground Truth vs Prediction')
    axes[0, 1].grid(True, alpha=0.3)

    error = y_pred - y_true
    axes[1, 0].hist(error, bins=50, edgecolor='black', alpha=0.7)
    axes[1, 0].set_xlabel('Prediction Error (°C)')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].set_title('Error Distribution Histogram')
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].plot(error, color='red', linewidth=1)
    axes[1, 1].axhline(y=0, color='black', linestyle='--', linewidth=1)
    axes[1, 1].set_xlabel('Sample Index')
    axes[1, 1].set_ylabel('Prediction Error (°C)')
    axes[1, 1].set_title('Error Sequence')
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(os.path.join(output_dir, f'{model_name.lower()}_prediction_plots.png'), dpi=150, bbox_inches='tight')
    plt.close()


def plot_profile_predictions(test_df, y_true, y_pred, model_name, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    profile_ids = test_df['profile_id'].unique()
    n_profiles = len(profile_ids)
    n_cols = 2
    n_rows = (n_profiles + 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 4 * n_rows))
    plt.suptitle(f'{model_name} Prediction Results per Profile', fontsize=16, y=0.98)

    if n_rows == 1 and n_cols == 1:
        axes = [[axes]]
    elif n_rows == 1:
        axes = [axes]
    elif n_cols == 1:
        axes = [[ax] for ax in axes]

    for i, pid in enumerate(profile_ids):
        row = i // n_cols
        col = i % n_cols
        ax = axes[row][col]

        mask = test_df['profile_id'] == pid
        idx = np.where(mask)[0]
        p_true = y_true[idx]
        p_pred = y_pred[idx]

        ax.plot(p_true, label='Ground Truth', color='green', linestyle='--', linewidth=1.5)
        ax.plot(p_pred, label='Prediction', color='blue', linewidth=1.5)
        ax.set_xlabel('Time Step')
        ax.set_ylabel('Rotor Temperature (°C)')
        ax.set_title(f'Profile {pid}')
        ax.legend()
        ax.grid(True, alpha=0.3)

    for i in range(n_profiles, n_rows * n_cols):
        row = i // n_cols
        col = i % n_cols
        axes[row][col].axis('off')

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(os.path.join(output_dir, f'{model_name.lower()}_profile_predictions.png'), dpi=150, bbox_inches='tight')
    plt.close()


output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'plots')

# ================= Teacher-forcing plots =================
yp = best_model.predict(X_test)
plot_prediction_results(y_test, yp, best_config['name'], output_dir)
plot_profile_predictions(test_df, y_test, yp, best_config['name'], output_dir)
print(f"{best_config['name']} teacher-forcing plots saved to {output_dir}")

# ==========================================
# Hybrid Recursive Prediction
# ==========================================
print(f"\n{'='*60}")
print("Hybrid Recursive Prediction (temp lags from ground truth / predictions)")
print(f"{'='*60}")

def hybrid_recursive_predict(model, X_base, test_df_in, feature_cols_in):
    """
    混合递归预测:
    - Tstator_lag_*: 使用真实 Tstator 值 (定子温度可测量)
    - Trotor_lag_*: 使用上一时刻的 Trotor 预测值 (转子温度需递归)
    - 适配单输出 MLP (Trotor), 原始 °C 尺度
    """
    X = X_base.copy()
    n = len(X)
    y_pred_recursive = np.zeros(n)

    TSTATOR_LAG_COLS = [feature_cols_in.index('Tstator_lag_1'),
                        feature_cols_in.index('Tstator_lag_2')]
    TROTOR_LAG_COLS = [feature_cols_in.index('Trotor_lag_1'),
                       feature_cols_in.index('Trotor_lag_2')]

    for pid in test_df_in['profile_id'].unique():
        mask = test_df_in['profile_id'] == pid
        idx = np.where(mask)[0]

        # Seed: 使用第一时刻的真实温度
        trotor_first = test_df_in['Trotor'].values[idx[0]]

        prev_trotor_1 = trotor_first
        prev_trotor_2 = trotor_first

        for t in range(len(idx)):
            i = idx[t]

            # Tstator lags: 使用真实值 (定子绕组可测量)
            if t >= 1:
                X[i, TSTATOR_LAG_COLS[0]] = test_df_in['Tstator'].values[idx[t-1]]
            if t >= 2:
                X[i, TSTATOR_LAG_COLS[1]] = test_df_in['Tstator'].values[idx[t-2]]

            # Trotor lags: 使用上一时刻的预测值 (递归)
            X[i, TROTOR_LAG_COLS[0]] = prev_trotor_1
            X[i, TROTOR_LAG_COLS[1]] = prev_trotor_2

            # 预测当前时刻
            pred = model.predict(X[i:i+1]).ravel()[0]
            pred = np.clip(pred, -20.0, 250.0)

            y_pred_recursive[i] = pred

            # 滚动更新
            prev_trotor_2 = prev_trotor_1
            prev_trotor_1 = pred

    return y_pred_recursive


# 递归预测评估
y_pred_rec = hybrid_recursive_predict(best_model, X_test.copy(), test_final, final_feature_cols)

rmse_rec = np.sqrt(mean_squared_error(y_test, y_pred_rec))
mae_rec = mean_absolute_error(y_test, y_pred_rec)
print(f"\n  {'Method':<22} {'RMSE (°C)':>12} {'MAE (°C)':>12}")
print(f"  {'-'*22} {'-'*12} {'-'*12}")
print(f"  {'Teacher-forcing':<22} {np.sqrt(mean_squared_error(y_test, yp)):>12.4f} {mean_absolute_error(y_test, yp):>12.4f}")
print(f"  {'Hybrid-recursive':<22} {rmse_rec:>12.4f} {mae_rec:>12.4f}")

# 递归预测绘图
plot_prediction_results(y_test, y_pred_rec, f"{best_config['name']}_recursive", output_dir)
plot_profile_predictions(test_df, y_test, y_pred_rec, f"{best_config['name']}_recursive", output_dir)
print(f"{best_config['name']} recursive prediction plots saved to {output_dir}")

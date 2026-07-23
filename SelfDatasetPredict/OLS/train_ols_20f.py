"""
OLS Motor Temperature Prediction - 20 Selected Features Version
Multi-output: predicts both Tstator and Trotor
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd, pickle, json
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error
from feature_engineering import (load_and_split_data, create_selected_features,
    evaluate_model, calculate_flops, measure_model_size,
    print_model_summary, save_results_to_json, TARGET_COL)

print("=" * 60)
print("OLS 模型训练 (20 精选特征) - 多目标: Tstator + Trotor")
print("=" * 60)

csv_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ipmsm_torque_dq_dataset.csv")
train_df, val_df, test_df, *_ = load_and_split_data(csv_path)

train_df, feature_cols = create_selected_features(train_df)
val_df, _ = create_selected_features(val_df, verbose=False)
test_df, _ = create_selected_features(test_df, verbose=False)

# 多目标: y shape = (n_samples, 2), 列顺序: [Tstator, Trotor]
X_train, y_train = train_df[feature_cols].values, train_df[TARGET_COL].values
X_val, y_val = val_df[feature_cols].values, val_df[TARGET_COL].values
X_test, y_test = test_df[feature_cols].values, test_df[TARGET_COL].values

# Ridge 搜索
best_ridge, best_val_rmse, best_alpha = None, float('inf'), 1.0
for alpha in [0.01, 0.1, 1.0, 10.0, 100.0]:
    p = Pipeline([('scaler', StandardScaler()), ('regressor', Ridge(alpha=alpha, random_state=42))])
    p.fit(X_train, y_train)
    v_rmse = np.sqrt(mean_squared_error(y_val, p.predict(X_val)))
    print(f"  Ridge alpha={alpha:.2f}: Val RMSE={v_rmse:.4f}")
    if v_rmse < best_val_rmse:
        best_val_rmse, best_alpha, best_ridge = v_rmse, alpha, p

# LASSO 搜索
best_lasso, best_val_rmse_lasso, best_alpha_lasso = None, float('inf'), 1.0
for alpha in [0.001, 0.005, 0.01, 0.1, 1.0, 10.0]:
    p = Pipeline([('scaler', StandardScaler()), ('regressor', Lasso(alpha=alpha, random_state=42, max_iter=10000))])
    p.fit(X_train, y_train)
    v_rmse = np.sqrt(mean_squared_error(y_val, p.predict(X_val)))
    print(f"  LASSO alpha={alpha:.3f}: Val RMSE={v_rmse:.4f}")
    if v_rmse < best_val_rmse_lasso:
        best_val_rmse_lasso, best_alpha_lasso, best_lasso = v_rmse, alpha, p

# OLS
ols = Pipeline([('scaler', StandardScaler()), ('regressor', LinearRegression())])
ols.fit(X_train, y_train)


# ================= 多目标系数提取与还原 =================
def get_original_scale_coefficients(pipeline_model, feature_names):
    """
    多目标版本: 从 Pipeline 中提取并还原回归系数。
    coef_ shape: (n_targets, n_features), intercept_ shape: (n_targets,)
    返回每个目标的 (std_intercept, std_coef, orig_intercept, orig_coef)
    """
    scaler = pipeline_model.named_steps['scaler']
    regressor = pipeline_model.named_steps['regressor']

    std_coef = regressor.coef_      # (n_targets, n_features)
    std_intercept = regressor.intercept_  # (n_targets,)

    # 还原到原始特征的系数 (对每个目标)
    orig_coef = std_coef / scaler.scale_  # broadcasting: (n_targets, n_features) / (n_features,)
    orig_intercept = std_intercept - np.sum(std_coef * scaler.mean_ / scaler.scale_, axis=1)

    return std_intercept, std_coef, orig_intercept, orig_coef


def print_coefficients(model_name, std_intercept, std_coef, orig_intercept, orig_coef, feature_names, target_names):
    """多目标版本: 分别打印每个目标的系数"""
    print(f"\n{'='*60}")
    print(f" {model_name} 模型拟合系数")
    print(f"{'='*60}")

    for t_idx, t_name in enumerate(target_names):
        print(f"\n  >>> 目标: {t_name} <<<")
        print(f"  【标准化尺度】截距: {std_intercept[t_idx]:.6f}")
        print(f"  {'特征名称':<30} {'标准化系数':<18} {'原始尺度系数':<18}")
        print(f"  {'-'*50}")
        for fname, s_c, o_c in zip(feature_names, std_coef[t_idx], orig_coef[t_idx]):
            print(f"  {fname:<30} {s_c:<18.6f} {o_c:<18.6f}")
        print(f"  【原始物理尺度】截距: {orig_intercept[t_idx]:.6f}")
    print(f"{'='*60}\n")
# ================================================================


# 评估 (加入 LASSO)
for name, model in [("OLS", ols), ("Ridge", best_ridge), ("LASSO", best_lasso)]:
    yp = model.predict(X_test)
    # 多目标: 默认为 uniform_average, 对各目标取平均
    metrics = {
        'RMSE': np.sqrt(mean_squared_error(y_test, yp)),
        'MAE': mean_absolute_error(y_test, yp),
        'Val_RMSE': np.sqrt(mean_squared_error(y_val, model.predict(X_val))),
        'Train_RMSE': np.sqrt(mean_squared_error(y_train, model.predict(X_train)))
    }
    # 分目标指标
    for t_idx, t_name in enumerate(TARGET_COL):
        metrics[f'RMSE_{t_name}'] = np.sqrt(mean_squared_error(y_test[:, t_idx], yp[:, t_idx]))
        metrics[f'MAE_{t_name}'] = mean_absolute_error(y_test[:, t_idx], yp[:, t_idx])

    flops, params = calculate_flops(None, 'linear', n_features=len(feature_cols))
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), f'{name.lower()}_model_20f.pkl')
    with open(path, 'wb') as f: pickle.dump(model, f)
    size = measure_model_size(model, path)
    print_model_summary(f"{name} (20 features)", metrics, {'flops_per_sample': flops, 'total_params': params}, size)

    # 输出拟合系数 (多目标)
    std_intercept, std_coef, orig_intercept, orig_coef = get_original_scale_coefficients(model, feature_cols)
    print_coefficients(name, std_intercept, std_coef, orig_intercept, orig_coef, feature_cols, TARGET_COL)

    # 打印分目标 Test RMSE
    for t_name in TARGET_COL:
        print(f"  {name} Test RMSE ({t_name}): {metrics[f'RMSE_{t_name}']:.4f} °C")


def plot_prediction_results(y_true, y_pred, model_name, output_dir):
    """
    多目标版本: 为每个目标分别绘制预测结果图
    y_true, y_pred shape: (n_samples, n_targets)
    """
    os.makedirs(output_dir, exist_ok=True)
    n_targets = y_true.shape[1]

    for t_idx, t_name in enumerate(TARGET_COL):
        yt = y_true[:, t_idx]
        yp = y_pred[:, t_idx]

        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        plt.suptitle(f'{model_name} - {t_name} Test Set Prediction Results', fontsize=16, y=0.98)

        axes[0, 0].plot(yt, label='Ground Truth', color='green', linestyle='--', linewidth=1.5)
        axes[0, 0].plot(yp, label='Prediction', color='blue', linewidth=1.5)
        axes[0, 0].set_xlabel('Sample Index')
        axes[0, 0].set_ylabel(f'{t_name} Temperature (°C)')
        axes[0, 0].set_title('Ground Truth vs Prediction')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

        axes[0, 1].scatter(yt, yp, alpha=0.6, s=20)
        axes[0, 1].plot([yt.min(), yt.max()], [yt.min(), yt.max()], 'r--', linewidth=2)
        axes[0, 1].set_xlabel('Ground Truth (°C)')
        axes[0, 1].set_ylabel('Prediction (°C)')
        axes[0, 1].set_title('Scatter Plot: Ground Truth vs Prediction')
        axes[0, 1].grid(True, alpha=0.3)

        error = yp - yt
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
        plt.savefig(os.path.join(output_dir, f'{model_name.lower()}_{t_name}_prediction_plots.png'), dpi=150, bbox_inches='tight')
        plt.close()


def plot_profile_predictions(test_df, y_true, y_pred, model_name, output_dir):
    """
    多目标版本: 为每个目标在每个 profile 上分别绘制
    y_true, y_pred shape: (n_samples, n_targets)
    """
    os.makedirs(output_dir, exist_ok=True)
    profile_ids = test_df['profile_id'].unique()
    n_profiles = len(profile_ids)
    n_cols = 2
    n_rows = (n_profiles + 1) // n_cols

    for t_idx, t_name in enumerate(TARGET_COL):
        yt = y_true[:, t_idx]
        yp = y_pred[:, t_idx]

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 4 * n_rows))
        plt.suptitle(f'{model_name} - {t_name} Prediction Results per Profile', fontsize=16, y=0.98)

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
            p_true = yt[idx]
            p_pred = yp[idx]

            ax.plot(p_true, label='Ground Truth', color='green', linestyle='--', linewidth=1.5)
            ax.plot(p_pred, label='Prediction', color='blue', linewidth=1.5)
            ax.set_xlabel('Time Step')
            ax.set_ylabel(f'{t_name} Temperature (°C)')
            ax.set_title(f'Profile {pid}')
            ax.legend()
            ax.grid(True, alpha=0.3)

        for i in range(n_profiles, n_rows * n_cols):
            row = i // n_cols
            col = i % n_cols
            axes[row][col].axis('off')

        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        plt.savefig(os.path.join(output_dir, f'{model_name.lower()}_{t_name}_profile_predictions.png'), dpi=150, bbox_inches='tight')
        plt.close()


output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'plots')

# ================= Teacher-forcing plots =================
for name, model in [("OLS", ols), ("Ridge", best_ridge), ("LASSO", best_lasso)]:
    yp = model.predict(X_test)
    plot_prediction_results(y_test, yp, name, output_dir)
    plot_profile_predictions(test_df, y_test, yp, name, output_dir)
    print(f"{name} teacher-forcing plots saved to {output_dir}")

# ==========================================
# Hybrid Recursive Prediction
# ==========================================
print(f"\n{'='*60}")
print("Hybrid Recursive Prediction (temperature lags from predictions)")
print(f"{'='*60}")

def hybrid_recursive_predict(model, X_base, test_df_in, feature_cols_in):
    """
    混合递归预测:
    - Tstator_lag_*: 使用真实 Tstator 值 (定子温度可测量)
    - Trotor_lag_*: 使用上一时刻的 Trotor 预测值 (转子温度需递归)
    适配 2 目标 (Tstator, Trotor)，原始 °C 尺度。

    Seed: 每个 profile 第一时刻的真实 Trotor 值。
    """
    X = X_base.copy()
    n = len(X)
    y_pred_recursive = np.zeros((n, len(TARGET_COL)))

    # 温度滞后特征列索引
    TSTATOR_LAG_COLS = [feature_cols_in.index('Tstator_lag_1'),
                        feature_cols_in.index('Tstator_lag_2')]
    TROTOR_LAG_COLS = [feature_cols_in.index('Trotor_lag_1'),
                       feature_cols_in.index('Trotor_lag_2')]

    TROTOR_IDX = TARGET_COL.index('Trotor')

    for pid in test_df_in['profile_id'].unique():
        mask = test_df_in['profile_id'] == pid
        idx = np.where(mask)[0]

        # Seed: 使用 profile 第一时刻的真实 Trotor 温度
        trotor_first = test_df_in['Trotor'].values[idx[0]]

        prev_trotor_1 = trotor_first   # lag_1 种子
        prev_trotor_2 = trotor_first   # lag_2 种子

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
            pred = model.predict(X[i:i+1]).ravel()
            # 裁剪到合理温度范围 (°C)
            pred = np.clip(pred, -20.0, 250.0)

            y_pred_recursive[i] = pred

            # 滚动更新 Trotor 滞后项
            prev_trotor_2 = prev_trotor_1
            prev_trotor_1 = pred[TROTOR_IDX]

    return y_pred_recursive


# 递归预测评估
print(f"\n  {'Model':<8} {'Method':<22} {'RMSE (°C)':>12} {'MAE (°C)':>12}")
print(f"  {'-'*8} {'-'*22} {'-'*12} {'-'*12}")

for name, model in [("OLS", ols), ("Ridge", best_ridge), ("LASSO", best_lasso)]:
    yp_rec = hybrid_recursive_predict(model, X_test.copy(), test_df, feature_cols)

    rmse = np.sqrt(mean_squared_error(y_test, yp_rec))
    mae = mean_absolute_error(y_test, yp_rec)
    print(f"  {name:<8} {'Hybrid-recursive':<22} {rmse:>12.4f} {mae:>12.4f}")

    # 分目标指标
    for t_idx, t_name in enumerate(TARGET_COL):
        rmse_t = np.sqrt(mean_squared_error(y_test[:, t_idx], yp_rec[:, t_idx]))
        mae_t = mean_absolute_error(y_test[:, t_idx], yp_rec[:, t_idx])
        print(f"  {'':<8} {'  -> ' + t_name:<22} {rmse_t:>12.4f} {mae_t:>12.4f}")

    # 递归预测绘图
    plot_prediction_results(y_test, yp_rec, f"{name}_recursive", output_dir)
    plot_profile_predictions(test_df, y_test, yp_rec, f"{name}_recursive", output_dir)
    print(f"  {name} recursive prediction plots saved to {output_dir}")

print("\nOLS, Ridge, LASSO training complete!")

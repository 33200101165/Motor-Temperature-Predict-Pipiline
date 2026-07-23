"""
LightGBM 电机温度预测模型
=========================
特征: 原始特征 + 热损失物理特征 + 时间特征 (EWMA + NARX)
算法: LightGBM LGBMRegressor
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import pickle
import json
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
import warnings
warnings.filterwarnings('ignore', category=UserWarning)

from feature_engineering import (
    load_and_split_data, add_heat_loss_features,
    create_ewma_features, create_narx_features,
    evaluate_model, calculate_flops, measure_model_size,
    print_model_summary, save_results_to_json,
    BASE_FEATURE_COLS, TARGET_COL
)

# ==========================================
# 1. 数据加载与划分
# ==========================================
print("=" * 60)
print("LightGBM 模型训练")
print("=" * 60)

csv_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ipmsm_torque_dq_dataset.csv")
train_df, val_df, test_df, train_ids, val_ids, test_ids = load_and_split_data(csv_path)

# ==========================================
# 2. 特征工程 (与 OLS/MLP/RF 保持一致)
# ==========================================

# 2a. 热损失物理特征
print("\n--- 添加热损失物理特征 ---")
train_df, phys_cols = add_heat_loss_features(train_df, BASE_FEATURE_COLS)
val_df, _ = add_heat_loss_features(val_df, BASE_FEATURE_COLS)
test_df, _ = add_heat_loss_features(test_df, BASE_FEATURE_COLS)

extended_cols = BASE_FEATURE_COLS + phys_cols

# 2b. EWMA 时间特征
print("\n--- 添加 EWMA 时间特征 ---")
train_ewma, ewma_full_cols = create_ewma_features(train_df, extended_cols, TARGET_COL, spans=[1, 3, 5, 7, 9])
val_ewma, _ = create_ewma_features(val_df, extended_cols, TARGET_COL, spans=[1, 3, 5, 7, 9])
test_ewma, _ = create_ewma_features(test_df, extended_cols, TARGET_COL, spans=[1, 3, 5, 7, 9])

# 2c. NARX 时间特征
print("\n--- 添加 NARX 时间特征 ---")
train_final, final_feature_cols = create_narx_features(train_ewma, ewma_full_cols, TARGET_COL, lags=5)
val_final, _ = create_narx_features(val_ewma, ewma_full_cols, TARGET_COL, lags=5)
test_final, _ = create_narx_features(test_ewma, ewma_full_cols, TARGET_COL, lags=5)

# ==========================================
# 3. 准备训练数据
# ==========================================
X_train = train_final[final_feature_cols].values
y_train = train_final[TARGET_COL].values.ravel()
X_val = val_final[final_feature_cols].values
y_val = val_final[TARGET_COL].values.ravel()
X_test = test_final[final_feature_cols].values
y_test = test_final[TARGET_COL].values.ravel()

n_features = len(final_feature_cols)
print(f"\n最终特征维度: {n_features}")

# ==========================================
# 4. LightGBM 配置搜索
# ==========================================
lgb_configs = [
    {
        'name': 'LGB-Small',
        'n_estimators': 200,
        'learning_rate': 0.1,
        'max_depth': 7,
        'num_leaves': 31,
    },
    {
        'name': 'LGB-Medium',
        'n_estimators': 500,
        'learning_rate': 0.05,
        'max_depth': 10,
        'num_leaves': 63,
    },
    {
        'name': 'LGB-Large',
        'n_estimators': 1000,
        'learning_rate': 0.03,
        'max_depth': 12,
        'num_leaves': 127,
    },
]

best_model = None
best_config = None
best_val_rmse = float('inf')

print("\n--- LightGBM 配置搜索 ---")
for config in lgb_configs:
    name = config['name']
    print(f"\n训练 {name}: n_estimators={config['n_estimators']}, "
          f"lr={config['learning_rate']}, max_depth={config['max_depth']}")

    lgb = LGBMRegressor(
        n_estimators=config['n_estimators'],
        learning_rate=config['learning_rate'],
        max_depth=config['max_depth'],
        num_leaves=config['num_leaves'],
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=0.1,
        n_jobs=-1,
        random_state=42,
        verbose=-1,
    )
    lgb.fit(X_train, y_train, eval_set=[(X_val, y_val)])

    y_val_pred = lgb.predict(X_val)
    val_rmse = np.sqrt(mean_squared_error(y_val, y_val_pred))
    y_test_pred = lgb.predict(X_test)
    test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
    test_mae = mean_absolute_error(y_test, y_test_pred)

    print(f"  Val RMSE: {val_rmse:.4f}, Test RMSE: {test_rmse:.4f}")

    if val_rmse < best_val_rmse:
        best_val_rmse = val_rmse
        best_model = lgb
        best_config = config

print(f"\n最佳 LGB 配置: {best_config['name']} (Val RMSE={best_val_rmse:.4f})")

# ==========================================
# 5. 模型评估
# ==========================================
print("\n--- 最终模型评估 ---")

y_pred_train = best_model.predict(X_train)
y_pred_val = best_model.predict(X_val)
y_pred_test = best_model.predict(X_test)

lgb_metrics = {
    'Train_RMSE': np.sqrt(mean_squared_error(y_train, y_pred_train)),
    'Val_RMSE': np.sqrt(mean_squared_error(y_val, y_pred_val)),
    'RMSE': np.sqrt(mean_squared_error(y_test, y_pred_test)),
    'MAE': mean_absolute_error(y_test, y_pred_test),
}
evaluate_model(y_test, y_pred_test, "Test")

# ==========================================
# 6. FLOPs 与模型大小
# ==========================================
flops_per_sample, total_params = calculate_flops(best_model, 'lgbm')

model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'lgb_model.pkl')
with open(model_path, 'wb') as f:
    pickle.dump(best_model, f)

size_info = measure_model_size(best_model, model_path)

# ==========================================
# 7. 输出结果
# ==========================================
flops_info = {
    'flops_per_sample': flops_per_sample,
    'total_params': total_params,
    'n_estimators': best_config['n_estimators'],
    'max_depth': best_config['max_depth'],
}

print_model_summary("LightGBM", lgb_metrics, flops_info, size_info)

results = {
    'lgbm': {
        'model_type': 'LGBMRegressor',
        'configuration': best_config['name'],
        'n_estimators': best_config['n_estimators'],
        'learning_rate': best_config['learning_rate'],
        'max_depth': best_config['max_depth'],
        'n_features': n_features,
        'metrics': lgb_metrics,
        'flops': flops_info,
        'size': size_info,
    }
}

save_results_to_json(results, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'lgb_results.json'))
print(f"\nLightGBM 模型训练完成! 模型保存至: {model_path}")

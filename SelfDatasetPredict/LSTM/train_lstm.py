"""
LSTM (长短期记忆网络) 电机温度预测模型
======================================
特征: 原始特征 + 热损失物理特征 (sliding window, LSTM 自行学习时序依赖)
算法: PyTorch LSTM
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import json
import warnings
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')

from feature_engineering import (
    load_and_split_data, add_heat_loss_features,
    evaluate_model, measure_pytorch_model_size,
    print_model_summary, save_results_to_json,
    BASE_FEATURE_COLS, TARGET_COL
)

# ==========================================
# 0. 配置参数
# ==========================================
SEQ_LEN = 30
BATCH_SIZE = 128
EPOCHS = 60
LR = 0.001
HIDDEN_SIZE = 64
NUM_LAYERS = 1
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print(f"使用设备: {DEVICE}")
print("=" * 60)
print("LSTM 模型训练 (sliding window)")
print("=" * 60)

# ==========================================
# 1. 数据加载与划分
# ==========================================
csv_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ipmsm_torque_dq_dataset.csv")
train_df, val_df, test_df, train_ids, val_ids, test_ids = load_and_split_data(csv_path)

# ==========================================
# 2. 特征工程 — 热损失物理特征
# ==========================================
# print("\n--- 添加热损失物理特征 ---")
# train_df, phys_cols = add_heat_loss_features(train_df, BASE_FEATURE_COLS)
# val_df, _ = add_heat_loss_features(val_df, BASE_FEATURE_COLS)
# test_df, _ = add_heat_loss_features(test_df, BASE_FEATURE_COLS)

# 添加 Trotor_lag_1 用于混合递归预测
train_df['Trotor_lag_1'] = train_df.groupby('profile_id')['Trotor'].shift(1)
val_df['Trotor_lag_1'] = val_df.groupby('profile_id')['Trotor'].shift(1)
test_df['Trotor_lag_1'] = test_df.groupby('profile_id')['Trotor'].shift(1)
train_df['Trotor_lag_1'] = train_df['Trotor_lag_1'].fillna(train_df['Trotor'])
val_df['Trotor_lag_1'] = val_df['Trotor_lag_1'].fillna(val_df['Trotor'])
test_df['Trotor_lag_1'] = test_df['Trotor_lag_1'].fillna(test_df['Trotor'])

LSTM_FEATURE_COLS = BASE_FEATURE_COLS + ['Trotor_lag_1']  # + phys_cols
n_features = len(LSTM_FEATURE_COLS)
print(f"LSTM 特征列: {n_features} 个 (含 Trotor_lag_1)")

# ==========================================
# 3. 数据标准化
# ==========================================
scaler_X = StandardScaler()
scaler_y = StandardScaler()

scaler_X.fit(train_df[LSTM_FEATURE_COLS].values)
scaler_y.fit(train_df[[TARGET_COL]].values)


# ==========================================
# 4. 构造滑动窗口序列
# ==========================================
def create_sliding_sequences(df, feature_cols, target_col, seq_len, scaler_X, scaler_y):
    X_list, y_list = [], []
    for pid, group in df.groupby('profile_id'):
        X_raw = scaler_X.transform(group[feature_cols].values)
        y_raw = scaler_y.transform(group[[target_col]].values).ravel()
        n = len(X_raw)
        if n > seq_len:
            for i in range(seq_len, n):
                X_list.append(X_raw[i - seq_len:i])
                y_list.append(y_raw[i])
    return np.stack(X_list), np.array(y_list)


print("\n构造滑动窗口序列...")
X_train, y_train = create_sliding_sequences(train_df, LSTM_FEATURE_COLS, TARGET_COL, SEQ_LEN, scaler_X, scaler_y)
X_val, y_val = create_sliding_sequences(val_df, LSTM_FEATURE_COLS, TARGET_COL, SEQ_LEN, scaler_X, scaler_y)
X_test, y_test = create_sliding_sequences(test_df, LSTM_FEATURE_COLS, TARGET_COL, SEQ_LEN, scaler_X, scaler_y)

print(f"训练集: {X_train.shape}, 验证集: {X_val.shape}, 测试集: {X_test.shape}")

X_train_t = torch.tensor(X_train, dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.float32).unsqueeze(-1)
X_val_t = torch.tensor(X_val, dtype=torch.float32)
y_val_t = torch.tensor(y_val, dtype=torch.float32).unsqueeze(-1)
X_test_t = torch.tensor(X_test, dtype=torch.float32)
y_test_t = torch.tensor(y_test, dtype=torch.float32).unsqueeze(-1)

train_dataset = TensorDataset(X_train_t, y_train_t)
val_dataset = TensorDataset(X_val_t, y_val_t)
test_dataset = TensorDataset(X_test_t, y_test_t)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)


# ==========================================
# 5. LSTM 模型定义
# ==========================================
class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2, output_size=1, dropout=0.2):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers,
                            batch_first=True, dropout=dropout if num_layers > 1 else 0)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # x: (batch, seq_len, features)
        lstm_out, (hn, cn) = self.lstm(x)
        # 取最后一个时间步
        last_out = lstm_out[:, -1, :]
        out = self.fc(last_out)
        return out


# ==========================================
# 6. 模型实例化与训练
# ==========================================
model = LSTMModel(
    input_size=n_features,
    hidden_size=HIDDEN_SIZE,
    num_layers=NUM_LAYERS,
    output_size=1,
    dropout=0.2
).to(DEVICE)

criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10)

print(f"\nLSTM 模型参数量: {sum(p.numel() for p in model.parameters()):,}")
print(f"开始训练 (共 {EPOCHS} 轮)...")

best_val_loss = float('inf')
best_model_state = None

for epoch in range(EPOCHS):
    model.train()
    train_loss = 0.0
    for X_batch, y_batch in train_loader:
        X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(X_batch)
        loss = criterion(outputs, y_batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        train_loss += loss.item() * X_batch.size(0)
    train_loss /= len(train_dataset)

    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            val_loss += loss.item() * X_batch.size(0)
    val_loss /= len(val_dataset)
    scheduler.step(val_loss)

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if (epoch + 1) % 10 == 0:
        print(f"Epoch [{epoch+1}/{EPOCHS}] - Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}")

model.load_state_dict(best_model_state)
model.to(DEVICE)
print(f"训练完成! 最佳 Val Loss (MSE, scaled): {best_val_loss:.6f}")


# ==========================================
# 7. 模型评估
# ==========================================
def evaluate_lstm(model, dataloader, scaler_y, split_name):
    model.eval()
    y_true_list = []
    y_pred_list = []
    with torch.no_grad():
        for X_batch, y_batch in dataloader:
            X_batch = X_batch.to(DEVICE)
            outputs = model(X_batch).cpu().numpy()
            y_pred_list.append(outputs)
            y_true_list.append(y_batch.numpy())

    y_pred_scaled = np.concatenate(y_pred_list, axis=0)
    y_true_scaled = np.concatenate(y_true_list, axis=0)
    y_pred_real = scaler_y.inverse_transform(y_pred_scaled)
    y_true_real = scaler_y.inverse_transform(y_true_scaled)

    rmse = np.sqrt(mean_squared_error(y_true_real, y_pred_real))
    mae = mean_absolute_error(y_true_real, y_pred_real)
    print(f"{split_name} RMSE: {rmse:.4f} °C")
    print(f"{split_name} MAE:  {mae:.4f} °C")
    return rmse, mae


print("\n--- LSTM 最终模型评估 ---")
train_rmse, train_mae = evaluate_lstm(model, train_loader, scaler_y, 'Train')
val_rmse, val_mae = evaluate_lstm(model, val_loader, scaler_y, 'Val')
test_rmse, test_mae = evaluate_lstm(model, test_loader, scaler_y, 'Test')

lstm_metrics = {
    'Train_RMSE': train_rmse,
    'Val_RMSE': val_rmse,
    'RMSE': test_rmse,
    'MAE': test_mae,
}

# ==========================================
# 8. FLOPs 与模型大小
# ==========================================
from feature_engineering import estimate_lstm_flops

flops_per_sample = estimate_lstm_flops(n_features, HIDDEN_SIZE, NUM_LAYERS, SEQ_LEN)
total_params = sum(p.numel() for p in model.parameters())

model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'lstm_model.pth')

size_info = measure_pytorch_model_size(model, model_path)

# ==========================================
# 9. 输出结果
# ==========================================
flops_info = {
    'flops_per_sample': flops_per_sample,
    'total_params': total_params,
    'hidden_size': HIDDEN_SIZE,
    'num_layers': NUM_LAYERS,
    'seq_len': SEQ_LEN,
}

print_model_summary("LSTM", lstm_metrics, flops_info, size_info)

results = {
    'lstm': {
        'model_type': 'LSTM',
        'architecture': f'LSTM-H{HIDDEN_SIZE}-L{NUM_LAYERS}-sliding',
        'n_features': n_features,
        'seq_len': SEQ_LEN,
        'metrics': lstm_metrics,
        'flops': flops_info,
        'size': size_info,
    }
}


# ==========================================
# 10. 绘制测试集预测结果对比图 (按工况分组)
# ==========================================
def plot_test_predictions(model, test_df, feature_cols, target_col, seq_len, scaler_X, scaler_y):
    model.eval()
    plot_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'plots')
    os.makedirs(plot_dir, exist_ok=True)

    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    axes = axes.flatten()

    for idx, pid in enumerate(sorted(test_df['profile_id'].unique())):
        profile_data = test_df[test_df['profile_id'] == pid].copy()
        
        X_raw = scaler_X.transform(profile_data[feature_cols].values)
        y_raw = scaler_y.transform(profile_data[[target_col]].values).ravel()
        
        X_seq = []
        for i in range(seq_len, len(X_raw)):
            X_seq.append(X_raw[i - seq_len:i])
        
        if len(X_seq) == 0:
            continue
        
        X_tensor = torch.tensor(np.stack(X_seq), dtype=torch.float32).to(DEVICE)
        
        with torch.no_grad():
            y_pred_scaled = model(X_tensor).cpu().numpy().ravel()
        
        y_true_scaled = y_raw[seq_len:]
        y_pred_real = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()
        y_true_real = scaler_y.inverse_transform(y_true_scaled.reshape(-1, 1)).ravel()

        ax = axes[idx]
        ax.plot(y_true_real, label='True', linestyle='--', color=colors[idx], linewidth=1.5)
        ax.plot(y_pred_real, label='Predicted', linestyle='-', color=colors[idx], linewidth=1.5)
        ax.set_title(f'Profile {pid}', fontsize=12, fontweight='bold')
        ax.set_xlabel('Sample Index', fontsize=10)
        ax.set_ylabel('Temperature (°C)', fontsize=10)
        ax.legend(fontsize=10)
        ax.grid(True, linestyle='--', alpha=0.7)

    plt.suptitle('LSTM Test Set Predictions by Profile', fontsize=14, fontweight='bold', y=0.98)
    plt.tight_layout()

    save_path = os.path.join(plot_dir, 'lstm_test_predictions_by_profile.png')
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"\n测试集预测结果对比图已保存至: {save_path}")


plot_test_predictions(model, test_df, LSTM_FEATURE_COLS, TARGET_COL, SEQ_LEN, scaler_X, scaler_y)

# ==========================================
# 11. Autoregressive Recursive Prediction
# ==========================================
print(f"\n{'='*60}")
print("Autoregressive Recursive Prediction (Trotor_lag_1 from prev prediction)")
print(f"{'='*60}")

TROTOR_LAG_IDX = LSTM_FEATURE_COLS.index('Trotor_lag_1')

def autoregressive_predict(model, df, feature_cols, target_col, seq_len,
                           scaler_X, scaler_y, device):
    """
    自回归预测: 每个 profile 内逐时间步滑动窗口,
    Trotor_lag_1 使用上一时刻的预测值 (非真实值).
    """
    model.eval()
    all_y_true, all_y_pred, all_pids = [], [], []

    for pid, group in df.groupby('profile_id'):
        X_raw = scaler_X.transform(group[feature_cols].values)
        y_raw = group[target_col].values  # DataFrame, shape (n, 2)
        n = len(X_raw)

        if n <= seq_len:
            continue

        # 取第一列 Trotor 的真实值 (target_col = ['Tstator', 'Trotor'])
        y_trotor = y_raw[:, 1] if y_raw.ndim > 1 else y_raw

        # Seed: 用真实 Trotor 值初始化
        prev_pred = y_trotor[seq_len - 1]  # 上一个时刻的真实值作为 lag_1 种子

        for i in range(seq_len, n):
            # 取当前传感器窗口 (全部真实)
            window = X_raw[i - seq_len:i].copy()
            # 替换 Trotor_lag_1: 用上一时刻的预测值 (scaled)
            prev_pred_scaled = scaler_y.transform([[0, prev_pred]])[0, 1]
            window[-1, TROTOR_LAG_IDX] = prev_pred_scaled

            # 预测
            X_tensor = torch.tensor(window[np.newaxis, ...], dtype=torch.float32).to(device)
            with torch.no_grad():
                pred_scaled = model(X_tensor).cpu().item()
            # inverse_transform 需要 2D 输入
            pred_scaled_2d = np.zeros((1, 2))
            pred_scaled_2d[0, 1] = pred_scaled
            pred = scaler_y.inverse_transform(pred_scaled_2d)[0, 1]
            pred = np.clip(pred, -20.0, 250.0)

            all_y_pred.append(pred)
            all_y_true.append(y_trotor[i])
            all_pids.append(pid)

            # 滚动更新
            prev_pred = pred

    return np.array(all_y_true), np.array(all_y_pred), np.array(all_pids)


y_auto_true, y_auto_pred, y_auto_pids = autoregressive_predict(
    model, test_df, LSTM_FEATURE_COLS, TARGET_COL, SEQ_LEN,
    scaler_X, scaler_y, DEVICE)

# 评估
rmse_auto = np.sqrt(mean_squared_error(y_auto_true, y_auto_pred))
mae_auto = mean_absolute_error(y_auto_true, y_auto_pred)

# 获取 teacher-forcing 的真实值和预测值用于比较
model.eval()
y_tf_true_list, y_tf_pred_list = [], []
with torch.no_grad():
    for X_batch, y_batch in test_loader:
        X_batch = X_batch.to(DEVICE)
        outputs = model(X_batch).cpu().numpy()
        y_tf_pred_list.append(outputs)
        y_tf_true_list.append(y_batch.numpy())
y_tf_pred_scaled = np.concatenate(y_tf_pred_list, axis=0)
y_tf_true_scaled = np.concatenate(y_tf_true_list, axis=0)
y_tf_pred_real = scaler_y.inverse_transform(y_tf_pred_scaled)
y_tf_true_real = scaler_y.inverse_transform(y_tf_true_scaled)
# 取 Trotor 列 (index 1)
y_tf_true_1d = y_tf_true_real[:, 1] if y_tf_true_real.ndim > 1 else y_tf_true_real.ravel()
y_tf_pred_1d = y_tf_pred_real[:, 1] if y_tf_pred_real.ndim > 1 else y_tf_pred_real.ravel()

print(f"\n  {'Method':<22} {'RMSE (°C)':>12} {'MAE (°C)':>12}")
print(f"  {'-'*22} {'-'*12} {'-'*12}")
print(f"  {'Teacher-forcing':<22} {np.sqrt(mean_squared_error(y_tf_true_1d, y_tf_pred_1d)):>12.4f} {mean_absolute_error(y_tf_true_1d, y_tf_pred_1d):>12.4f}")
print(f"  {'Autoregressive':<22} {rmse_auto:>12.4f} {mae_auto:>12.4f}")

# 自回归预测绘图
plot_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'plots')
os.makedirs(plot_dir, exist_ok=True)

unique_pids = np.unique(y_auto_pids)
n_profiles = len(unique_pids)
n_cols = 2
n_rows = (n_profiles + 1) // n_cols

fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 4 * n_rows))
plt.suptitle('LSTM Autoregressive Prediction Results per Profile', fontsize=16, y=0.98)

if n_rows == 1 and n_cols == 1:
    axes = [[axes]]
elif n_rows == 1:
    axes = [axes]
elif n_cols == 1:
    axes = [[ax] for ax in axes]

for i, pid in enumerate(unique_pids):
    row = i // n_cols
    col = i % n_cols
    ax = axes[row][col]

    mask = y_auto_pids == pid
    ax.plot(y_auto_true[mask], label='Ground Truth', color='green', linestyle='--', linewidth=1.5)
    ax.plot(y_auto_pred[mask], label='Autoregressive', color='#ff7f0e', linewidth=1.5)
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
plt.savefig(os.path.join(plot_dir, 'lstm_autoregressive_profile_predictions.png'), dpi=150, bbox_inches='tight')
plt.close()
print(f"LSTM autoregressive prediction plots saved to {plot_dir}")

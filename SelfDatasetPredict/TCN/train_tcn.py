"""
TCN (时间卷积网络) 电机温度预测模型
====================================
特征: 仅热损失物理特征 (不添加手工时间特征, TCN自身学习时序依赖)
算法: PyTorch TCN with sliding window sequences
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
SEQ_LEN = 30         # 输入序列长度 (lookback window)
BATCH_SIZE = 128
EPOCHS = 60
LR = 0.001
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print(f"使用设备: {DEVICE}")
print("=" * 60)
print("TCN 模型训练 (仅使用热损失物理特征, sliding window)")
print("=" * 60)

# ==========================================
# 1. 数据加载与划分
# ==========================================
csv_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ipmsm_torque_dq_dataset.csv")
train_df, val_df, test_df, train_ids, val_ids, test_ids = load_and_split_data(csv_path)

# ==========================================
# 2. 特征工程 — 仅添加热损失物理特征 (无时间特征)
# ==========================================
# print("\n--- 添加热损失物理特征 (TCN 不需要手工时间特征) ---")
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

TCN_FEATURE_COLS = BASE_FEATURE_COLS + ['Trotor_lag_1']  # + phys_cols
n_features = len(TCN_FEATURE_COLS)
print(f"TCN 特征列: {n_features} 个 (含 Trotor_lag_1)")

# ==========================================
# 3. 数据标准化
# ==========================================
scaler_X = StandardScaler()
scaler_y = StandardScaler()

scaler_X.fit(train_df[TCN_FEATURE_COLS].values)
scaler_y.fit(train_df[[TARGET_COL]].values)

# ==========================================
# 4. 构造滑动窗口序列 (per profile, 无跨profile泄漏)
# ==========================================
def create_sliding_sequences(df, feature_cols, target_col, seq_len, scaler_X, scaler_y, fit_scalers=False):
    """
    在每个 profile 内部构建滑动窗口序列。
    每个样本: X = [t-seq_len+1, ..., t], y = target at t
    """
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
X_train, y_train = create_sliding_sequences(train_df, TCN_FEATURE_COLS, TARGET_COL, SEQ_LEN, scaler_X, scaler_y)
X_val, y_val = create_sliding_sequences(val_df, TCN_FEATURE_COLS, TARGET_COL, SEQ_LEN, scaler_X, scaler_y)
X_test, y_test = create_sliding_sequences(test_df, TCN_FEATURE_COLS, TARGET_COL, SEQ_LEN, scaler_X, scaler_y)

print(f"训练集: {X_train.shape}, 验证集: {X_val.shape}, 测试集: {X_test.shape}")

# 转换为 PyTorch tensors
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
# 5. TCN 模型定义
# ==========================================
class Chomp1d(nn.Module):
    def __init__(self, chomp_size):
        super(Chomp1d, self).__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        return x[:, :, :-self.chomp_size].contiguous()


class TemporalBlock(nn.Module):
    def __init__(self, n_inputs, n_outputs, kernel_size, stride, dilation, padding, dropout=0.2):
        super(TemporalBlock, self).__init__()
        self.chomp_size = padding
        self.conv1 = nn.Conv1d(n_inputs, n_outputs, kernel_size,
                               stride=stride, padding=padding, dilation=dilation)
        self.chomp1 = Chomp1d(self.chomp_size)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(n_outputs, n_outputs, kernel_size,
                               stride=stride, padding=padding, dilation=dilation)
        self.chomp2 = Chomp1d(self.chomp_size)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)
        self.net = nn.Sequential(
            self.conv1, self.chomp1, self.relu1, self.dropout1,
            self.conv2, self.chomp2, self.relu2, self.dropout2
        )
        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        if out.size(2) != res.size(2):
            out = out[:, :, :res.size(2)]
        return self.relu(out + res)


class TCNModel(nn.Module):
    def __init__(self, input_size, num_channels=[64, 32], kernel_size=3, output_size=1, dropout=0.2):
        super(TCNModel, self).__init__()
        layers = []
        num_levels = len(num_channels)
        for i in range(num_levels):
            dilation_size = 2 ** i
            in_channels = input_size if i == 0 else num_channels[i-1]
            out_channels = num_channels[i]
            padding = (kernel_size - 1) * dilation_size
            layers += [TemporalBlock(in_channels, out_channels, kernel_size,
                                     stride=1, dilation=dilation_size,
                                     padding=padding, dropout=dropout)]
        self.network = nn.Sequential(*layers)
        # 对最后一个时间步做预测
        self.fc = nn.Linear(num_channels[-1], output_size)

    def forward(self, x):
        # x: (batch, seq_len, features) -> (batch, features, seq_len)
        x = x.permute(0, 2, 1)
        out = self.network(x)
        # 取最后一个时间步
        last_out = out[:, :, -1]
        out = self.fc(last_out)
        return out


# ==========================================
# 6. 模型实例化与训练
# ==========================================
model = TCNModel(
    input_size=n_features,
    num_channels=[64, 32],
    kernel_size=3,
    output_size=1,
    dropout=0.2
).to(DEVICE)

criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10)

print(f"\nTCN 模型参数量: {sum(p.numel() for p in model.parameters()):,}")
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

# 加载最佳模型
model.load_state_dict(best_model_state)
model.to(DEVICE)
print(f"训练完成! 最佳 Val Loss (MSE, scaled): {best_val_loss:.6f}")


# ==========================================
# 7. 模型评估
# ==========================================
def evaluate_tcn(model, dataloader, scaler_y, split_name):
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
    return rmse, mae, y_true_real, y_pred_real


print("\n--- TCN 最终模型评估 ---")
train_rmse, train_mae, _, _ = evaluate_tcn(model, train_loader, scaler_y, 'Train')
val_rmse, val_mae, _, _ = evaluate_tcn(model, val_loader, scaler_y, 'Val')
test_rmse, test_mae, y_test_true, y_test_pred = evaluate_tcn(model, test_loader, scaler_y, 'Test')

tcn_metrics = {
    'Train_RMSE': train_rmse,
    'Val_RMSE': val_rmse,
    'RMSE': test_rmse,
    'MAE': test_mae,
}

# ==========================================
# 8. FLOPs 与模型大小
# ==========================================
from feature_engineering import estimate_tcn_flops

flops_per_sample = estimate_tcn_flops(n_features, [64, 32], 3, SEQ_LEN)
total_params = sum(p.numel() for p in model.parameters())

model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tcn_model.pth')
torch.save({
    'model_state_dict': model.state_dict(),
    'scaler_X': scaler_X,
    'scaler_y': scaler_y,
    'feature_cols': TCN_FEATURE_COLS,
    'model_type': 'TCN',
    'seq_len': SEQ_LEN,
}, model_path)

size_info = measure_pytorch_model_size(model, model_path)

# ==========================================
# 9. 输出结果
# ==========================================
flops_info = {
    'flops_per_sample': flops_per_sample,
    'total_params': total_params,
    'num_channels': [64, 32],
    'kernel_size': 3,
    'seq_len': SEQ_LEN,
}

print_model_summary("TCN (Temporal ConvNet)", tcn_metrics, flops_info, size_info)

results = {
    'tcn': {
        'model_type': 'TCN',
        'architecture': 'TCN-64-32-sliding',
        'n_features': n_features,
        'seq_len': SEQ_LEN,
        'feature_type': 'physics_only (no manual time features)',
        'metrics': tcn_metrics,
        'flops': flops_info,
        'size': size_info,
    }
}

save_results_to_json(results, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tcn_results.json'))


def get_predictions_per_profile(model, df, feature_cols, target_col, seq_len, scaler_X, scaler_y):
    model.eval()
    predictions = []
    truths = []
    profile_ids = []
    
    for pid, group in df.groupby('profile_id'):
        X_raw = scaler_X.transform(group[feature_cols].values)
        y_raw = scaler_y.transform(group[[target_col]].values).ravel()
        n = len(X_raw)
        
        if n > seq_len:
            X_seq = np.array([X_raw[i - seq_len:i] for i in range(seq_len, n)])
            X_tensor = torch.tensor(X_seq, dtype=torch.float32).to(DEVICE)
            
            with torch.no_grad():
                pred_scaled = model(X_tensor).cpu().numpy().ravel()
            
            pred_real = scaler_y.inverse_transform(pred_scaled.reshape(-1, 1)).ravel()
            truth_real = scaler_y.inverse_transform(y_raw[seq_len:].reshape(-1, 1)).ravel()
            
            predictions.extend(pred_real)
            truths.extend(truth_real)
            profile_ids.extend([pid] * len(pred_real))
    
    return np.array(truths), np.array(predictions), np.array(profile_ids)


def plot_profile_predictions(test_df, y_true, y_pred, profile_ids, model_name, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    
    unique_profiles = np.unique(profile_ids)
    n_profiles = len(unique_profiles)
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
    
    for i, pid in enumerate(unique_profiles):
        row = i // n_cols
        col = i % n_cols
        ax = axes[row][col]
        
        mask = profile_ids == pid
        p_true = y_true[mask]
        p_pred = y_pred[mask]
        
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


y_true, y_pred, profile_ids = get_predictions_per_profile(
    model, test_df, TCN_FEATURE_COLS, TARGET_COL, SEQ_LEN, scaler_X, scaler_y
)

output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'plots')
plot_profile_predictions(test_df, y_true, y_pred, profile_ids, 'TCN', output_dir)
print(f"TCN teacher-forcing plots saved to {output_dir}")

# ==========================================
# 11. Autoregressive Recursive Prediction
# ==========================================
print(f"\n{'='*60}")
print("Autoregressive Recursive Prediction (Trotor_lag_1 from prev prediction)")
print(f"{'='*60}")

TROTOR_LAG_IDX = TCN_FEATURE_COLS.index('Trotor_lag_1')

def autoregressive_predict_tcn(model, df, feature_cols, target_col, seq_len,
                                scaler_X, scaler_y, device):
    """
    自回归预测: 每个 profile 内逐时间步滑动窗口,
    Trotor_lag_1 使用上一时刻的预测值 (非真实值).
    """
    model.eval()
    all_y_true, all_y_pred, all_pids = [], [], []

    for pid, group in df.groupby('profile_id'):
        X_raw = scaler_X.transform(group[feature_cols].values)
        y_raw = group[target_col].values
        n = len(X_raw)

        if n <= seq_len:
            continue

        y_trotor = y_raw[:, 1] if y_raw.ndim > 1 else y_raw

        # Seed: 用真实 Trotor 值初始化
        prev_pred = y_trotor[seq_len - 1]

        for i in range(seq_len, n):
            window = X_raw[i - seq_len:i].copy()
            # 替换 Trotor_lag_1 为上一时刻的预测值 (scaled)
            prev_pred_scaled = scaler_y.transform([[0, prev_pred]])[0, 1]
            window[-1, TROTOR_LAG_IDX] = prev_pred_scaled

            X_tensor = torch.tensor(window[np.newaxis, ...], dtype=torch.float32).to(device)
            with torch.no_grad():
                pred_scaled = model(X_tensor).cpu().item()
            pred_scaled_2d = np.zeros((1, 2))
            pred_scaled_2d[0, 1] = pred_scaled
            pred = scaler_y.inverse_transform(pred_scaled_2d)[0, 1]
            pred = np.clip(pred, -20.0, 250.0)

            all_y_pred.append(pred)
            all_y_true.append(y_trotor[i])
            all_pids.append(pid)

            prev_pred = pred

    return np.array(all_y_true), np.array(all_y_pred), np.array(all_pids)


y_auto_true, y_auto_pred, y_auto_pids = autoregressive_predict_tcn(
    model, test_df, TCN_FEATURE_COLS, TARGET_COL, SEQ_LEN,
    scaler_X, scaler_y, DEVICE)

# 评估
rmse_auto = np.sqrt(mean_squared_error(y_auto_true, y_auto_pred))
mae_auto = mean_absolute_error(y_auto_true, y_auto_pred)

# Teacher-forcing 比较 (只取 Trotor 列)
y_tf_true_1d = y_true[:, 1] if y_true.ndim > 1 else y_true.ravel()
y_tf_pred_1d = y_pred[:, 1] if y_pred.ndim > 1 else y_pred.ravel()

print(f"\n  {'Method':<22} {'RMSE (°C)':>12} {'MAE (°C)':>12}")
print(f"  {'-'*22} {'-'*12} {'-'*12}")
print(f"  {'Teacher-forcing':<22} {np.sqrt(mean_squared_error(y_tf_true_1d, y_tf_pred_1d)):>12.4f} {mean_absolute_error(y_tf_true_1d, y_tf_pred_1d):>12.4f}")
print(f"  {'Autoregressive':<22} {rmse_auto:>12.4f} {mae_auto:>12.4f}")

# 自回归预测绘图
os.makedirs(output_dir, exist_ok=True)

unique_pids = np.unique(y_auto_pids)
n_profiles = len(unique_pids)
n_cols = 2
n_rows = (n_profiles + 1) // n_cols

fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 4 * n_rows))
plt.suptitle('TCN Autoregressive Prediction Results per Profile', fontsize=16, y=0.98)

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
    ax.plot(y_auto_pred[mask], label='Autoregressive', color='#d62728', linewidth=1.5)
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
plt.savefig(os.path.join(output_dir, 'tcn_autoregressive_profile_predictions.png'), dpi=150, bbox_inches='tight')
plt.close()
print(f"TCN autoregressive prediction plots saved to {output_dir}")

"""
电机温度预测 — 统一特征工程与评估模块
==============================================
功能：
  1. 统一的数据加载与 Group-level 划分 (70/15/15, random_state=42)
  2. 热损失物理特征工程 (铜损、铁损、电功率、机械功率、散热等)
  3. 时间特征工程 (EWMA, NARX, 滑动窗口)
  4. 统一评估指标 (MAE, RMSE)
  5. FLOPs 估算
  6. 模型大小测量 (磁盘 + 内存)

所有模型共用此模块，保证实验设计一致。
"""

import pandas as pd
import numpy as np
import os
import sys
import pickle
import json
from sklearn.model_selection import cross_validate
from sklearn.metrics import mean_squared_error, mean_absolute_error, make_scorer
from sklearn.preprocessing import StandardScaler

# ==========================================
# 0. 全局配置
# ==========================================
RANDOM_SEED = 42
TRAIN_RATIO = 0.80
VAL_RATIO = 0.20
TEST_PROFILES = [81, 82, 83,84]
BASE_FEATURE_COLS = ['i_d', 'i_q', 'u_d', 'u_q', 'motor_speed', 'torque', 'ambient']
TARGET_COL = [ 'Tstator', 'Trotor']

# ==========================================
# 1. 统一数据加载与划分
# ==========================================

def load_and_split_data(csv_path="ipmsm_torque_dq_dataset.csv"):
    """
    加载数据并按照 profile_id 进行 Group-level 划分。

    划分策略: 测试集为 TEST_PROFILES 指定的工况，剩余工况按 TRAIN_RATIO:VAL_RATIO 划分为训练集和验证集。
    random_state = 42

    返回:
        train_df, val_df, test_df: 划分后的 DataFrame
        train_ids, val_ids, test_ids: 各集合的 profile_id 列表
    """
    df = pd.read_csv(csv_path)

    # 获取所有唯一的 profile_id
    all_profile_ids = list(df['profile_id'].unique())
    
    # 1. 剔除测试工况，获取可用于训练和验证的工况
    available_ids = [pid for pid in all_profile_ids if pid not in TEST_PROFILES]
    
    # 2. 打乱可用工况的顺序
    np.random.seed(RANDOM_SEED)
    np.random.shuffle(available_ids)

    # 3. 在可用工况中划分训练集和验证集
    n_available = len(available_ids)
    train_ids = available_ids[:int(n_available * TRAIN_RATIO)]
    val_ids = available_ids[int(n_available * TRAIN_RATIO):]  # 因为 TRAIN_RATIO + VAL_RATIO = 1.0，所以剩余全部为 val_ids
    
    # 测试集的 id 即为指定的 TEST_PROFILES（确保它们在数据集中存在）
    test_ids = [pid for pid in TEST_PROFILES if pid in all_profile_ids]

    # 4. 根据划分好的 id 提取对应的 DataFrame
    train_df = df[df['profile_id'].isin(train_ids)].copy()
    val_df = df[df['profile_id'].isin(val_ids)].copy()
    test_df = df[df['profile_id'].isin(test_ids)].copy()

    print(f"数据划分完成: Train={len(train_df)} ({len(train_ids)} profiles), "
          f"Val={len(val_df)} ({len(val_ids)} profiles), "
          f"Test={len(test_df)} ({len(test_ids)} profiles)")

    return train_df, val_df, test_df, train_ids, val_ids, test_ids


# ==========================================
# 2. 热损失物理特征工程
# ==========================================

def add_heat_loss_features(df, feature_cols=None):
    """
    添加电机热损失相关的物理特征。

    物理原理:
      - 铜损 (I²R): P_cu ∝ i_d² + i_q², 电流通过绕组产生的焦耳热
      - 铁损 (磁滞+涡流): 与转速和磁通量相关, 近似 ∝ ω * sqrt(i_d² + i_q²)
      - 电功率: P_elec = u_d*i_d + u_q*i_q
      - 机械功率: P_mech = torque * ω (ω = motor_speed * 2π/60)
      - 热平衡功率: P_heat = P_elec - P_mech (净发热)
      - 散热驱动力: Tstator - ambient (温度差驱动对流散热)
      - 铜损累积: 按 profile 累积的铜损能量 (模拟热累积效应)

    参数:
        df: 包含原始特征的 DataFrame
        feature_cols: 原始特征列名列表

    返回:
        df_out: 添加物理特征后的 DataFrame
        new_phys_cols: 新增的物理特征列名列表
    """
    if feature_cols is None:
        feature_cols = BASE_FEATURE_COLS

    df_out = df.copy()
    new_cols = []

    # --- 电流相关特征 ---
    # 电流平方和 (铜损代理变量: I²R)
    df_out['i_sq_sum'] = df_out['i_d']**2 + df_out['i_q']**2
    new_cols.append('i_sq_sum')

    # 电流幅值
    df_out['i_magnitude'] = np.sqrt(df_out['i_d']**2 + df_out['i_q']**2)
    new_cols.append('i_magnitude')

    # d轴电流平方 (单独铜损分量)
    df_out['i_d_sq'] = df_out['i_d']**2
    new_cols.append('i_d_sq')

    # q轴电流平方 (单独铜损分量, 通常主导)
    df_out['i_q_sq'] = df_out['i_q']**2
    new_cols.append('i_q_sq')

    # --- 功率相关特征 ---
    # 电功率 (输入电功率)
    df_out['p_elec'] = df_out['u_d'] * df_out['i_d'] + df_out['u_q'] * df_out['i_q']
    new_cols.append('p_elec')

    # d轴电功率分量
    df_out['p_elec_d'] = df_out['u_d'] * df_out['i_d']
    new_cols.append('p_elec_d')

    # q轴电功率分量
    df_out['p_elec_q'] = df_out['u_q'] * df_out['i_q']
    new_cols.append('p_elec_q')

    # 机械功率 (torque * angular_velocity)
    # ω = motor_speed * 2π / 60 (rad/s)
    df_out['p_mech'] = df_out['torque'] * df_out['motor_speed'] * (2 * np.pi / 60)
    new_cols.append('p_mech')

    # 净热功率 (电功率 - 机械功率 ≈ 损耗转化的热量)
    df_out['p_heat'] = df_out['p_elec'] - df_out['p_mech']
    new_cols.append('p_heat')

    # 损耗效率 (损耗/电功率, 反映电机效率)
    df_out['loss_ratio'] = np.where(
        np.abs(df_out['p_elec']) > 1e-6,
        df_out['p_heat'] / (np.abs(df_out['p_elec']) + 1e-6),
        0
    )
    new_cols.append('loss_ratio')

    # --- 铁损代理特征 ---
    # 铁损 ∝ 转速 × 磁通 (磁通近似正比于电流幅值)
    df_out['iron_loss_proxy'] = df_out['motor_speed'] * df_out['i_magnitude']
    new_cols.append('iron_loss_proxy')

    # 转速平方 (涡流损耗近似 ∝ f²)
    df_out['speed_sq'] = df_out['motor_speed']**2
    new_cols.append('speed_sq')

    # --- 散热相关特征 ---
    # 温度差 (定子温度 - 环境温度): 驱动对流散热的温差
    df_out['delta_T'] = df_out['Tstator'] - df_out['ambient']
    new_cols.append('delta_T')

    # 散热功率代理 (温差 × 转速, 转速越高风冷效果越好)
    df_out['cooling_proxy'] = df_out['delta_T'] * df_out['motor_speed']
    new_cols.append('cooling_proxy')

    # --- 电压幅值 ---
    df_out['u_magnitude'] = np.sqrt(df_out['u_d']**2 + df_out['u_q']**2)
    new_cols.append('u_magnitude')

    # --- 铜损累积特征 (按 profile 分组累积, 模拟热累积) ---
    df_out['copper_loss_cumsum'] = df_out.groupby('profile_id')['i_sq_sum'].cumsum()
    new_cols.append('copper_loss_cumsum')

    # 铜损指数移动平均 (短期热积累)
    df_out['copper_loss_ewma'] = df_out.groupby('profile_id')['i_sq_sum'].transform(
        lambda x: x.ewm(span=5, min_periods=1).mean()
    )
    new_cols.append('copper_loss_ewma')

    # --- 功率变化率 (反映工况变化剧烈程度) ---
    df_out['p_elec_diff'] = df_out.groupby('profile_id')['p_elec'].diff().fillna(0)
    new_cols.append('p_elec_diff')

    df_out['torque_diff'] = df_out.groupby('profile_id')['torque'].diff().fillna(0)
    new_cols.append('torque_diff')

    # --- 交互特征 ---
    # 转矩 × 电流 (负载与电流的交互)
    df_out['torque_i_interact'] = df_out['torque'] * df_out['i_magnitude']
    new_cols.append('torque_i_interact')

    print(f"添加了 {len(new_cols)} 个热损失物理特征: {new_cols}")

    return df_out, new_cols


# ==========================================
# 3. 时间特征工程 (保留原有方法)
# ==========================================

def create_sliding_window_features(df, feature_cols, target_col, window_size=5):
    """滑动窗口：提取历史原始值 + 均值 + 标准差"""
    df_out = df.copy()
    new_lag_cols = []
    for col in feature_cols:
        for i in range(1, window_size + 1):
            lag_col_name = f'{col}_lag_{i}'
            df_out[lag_col_name] = df_out.groupby('profile_id')[col].shift(i)
            new_lag_cols.append(lag_col_name)

        mean_col_name = f'{col}_roll_mean'
        std_col_name = f'{col}_roll_std'
        df_out[mean_col_name] = df_out.groupby('profile_id')[col].shift(1).rolling(
            window=window_size, min_periods=1).mean().reset_index(level=0, drop=True)
        df_out[std_col_name] = df_out.groupby('profile_id')[col].shift(1).rolling(
            window=window_size, min_periods=1).std().reset_index(level=0, drop=True)
        new_lag_cols.extend([mean_col_name, std_col_name])

    df_out = df_out.fillna(0)
    final_feature_cols = feature_cols + new_lag_cols
    print(f"滑动窗口特征: 新增 {len(new_lag_cols)} 列, 总特征数 {len(final_feature_cols)}")
    return df_out, final_feature_cols


def create_ewma_features(df, feature_cols, target_col, spans=[1, 3, 5, 7, 9]):
    """EWMA：对 target 增加不同 span 的指数加权移动平均特征"""
    df_out = df.copy()
    new_lag_cols = []

    shifted_target = df_out.groupby('profile_id')[target_col].shift(1)

    for span in spans:
        ewma_col_name = f'{target_col}_ewma_span_{span}'
        df_out[ewma_col_name] = shifted_target.groupby(
            df_out['profile_id']).transform(lambda x: x.ewm(span=span, min_periods=1).mean())
        new_lag_cols.append(ewma_col_name)

    # 短期和长期 EWMA 的差值, 捕捉温度变化趋势
    if len(spans) >= 2:
        short_col = f'{target_col}_ewma_span_{spans[0]}'
        long_col = f'{target_col}_ewma_span_{spans[-1]}'
        trend_col_name = f'{target_col}_ewma_trend'
        df_out[trend_col_name] = df_out[short_col] - df_out[long_col]
        new_lag_cols.append(trend_col_name)

    df_out = df_out.fillna(0)
    final_feature_cols = feature_cols + new_lag_cols
    print(f"EWMA特征: 新增 {len(new_lag_cols)} 列, 总特征数 {len(final_feature_cols)}")
    return df_out, final_feature_cols


def create_narx_features(df, feature_cols, target_col, lags=5):
    """NARX：引入历史目标值作为特征"""
    df_out = df.copy()
    new_lag_cols = []
    for i in range(1, lags + 1):
        lag_col_name = f'{target_col}_lag_{i}'
        df_out[lag_col_name] = df_out.groupby('profile_id')[target_col].shift(i)
        new_lag_cols.append(lag_col_name)

    df_out = df_out.fillna(0)
    final_feature_cols = feature_cols + new_lag_cols
    print(f"NARX特征: 新增 {len(new_lag_cols)} 列, 总特征数 {len(final_feature_cols)}")
    return df_out, final_feature_cols


# ==========================================
# 4. 精选 20 特征工程 (基于 MIC + Pearson + 滞后相关性 + 冗余度分析)
# ==========================================

# 最终入选的 20 个特征及其入选理由
SELECTED_FEATURE_SPEC = {
    # === 时间特征 (3) ===
    "Trotor_lag_1":       "MIC=1.0, 最近邻历史温度, 最强单特征",
    "Trotor_lag_5":       "MIC=1.0, 长滞后温度记忆, 与lag_1互补(不冗余: 虽然r=0.999但滞后期不同)",
    #"Trotor_ewma_span_50":"NEW, 超长热惯性平滑 (替换短span=1/3/5/7/9), 滞后分析显示最优lag≈50",

    # === 原始电气/机械基础 (7, 排除 ambient) ===
    "i_d":                "MIC=0.53, 滞后增益+0.13 (lag=100), Pearson低但MIC高→非线性关系",
    "i_q":                "MIC=0.42, q轴电流, 与torque r=0.97但各有独立物理意义",
    "u_d":                "MIC=0.24, d轴电压, 与p_elec r=-0.96但保留以覆盖电压维度",
    "u_q":                "MIC=0.27, q轴电压, 滞后增益+0.10 (lag=50)",
    "motor_speed":        "MIC=0.13, 本身弱但滞后增益+0.07 (lag=50), 且物理意义不可替代",
    "torque":             "MIC=0.44, MI=2.85极高, 负载核心指标",
    "Tstator":            "MIC=0.81, 最强物理特征, 最优lag=10时r=0.94",

    # === 铜损物理特征 (3) ===
    "i_sq_sum":           "MIC=0.38, 铜损代理 I²R, 滞后增益+0.16 (lag=50)",
    "copper_loss_cumsum": "MIC=0.62, 累积铜损, 最强物理派生特征, 瞬时最优",
    "i_d_sq":             "MIC=0.45, d轴铜损分量, 滞后增益+0.14 (lag=50)",

    # === 功率特征 (3) ===
    "p_elec":             "MIC=0.28, 输入电功率, 滞后增益+0.10 (lag=100)",
    "p_mech":             "MIC=0.22, 机械功率, MI=2.45极高",
    "p_heat":             "MIC=0.21, 净热功率 = p_elec - p_mech, 直接表征发热",

    # === 热/交互/铁损特征 (4) ===
    "cooling_proxy":      "MIC=0.56, 散热代理 = ΔT×speed, 第二强物理特征, 最优lag=20",
    "torque_i_interact":  "MIC=0.52, 负载×电流交互, 捕获非线性耦合",
    "iron_loss_proxy":    "MIC=0.22, 铁损代理 = speed×|I|, 滞后增益+0.10 (lag=100)",
    #"i_sq_sum_lag_50":   "NEW, 铜损长滞后特征, 滞后分析r从0.15→0.30 (+0.16增益)",
}


def create_selected_features(df, verbose=True):
    """
    生成精选的 20 个特征, 包含:
      - 3 个时间特征 (lag_1, lag_5, ewma_span_50)
      - 7 个原始基础特征 (i_d, i_q, u_d, u_q, motor_speed, torque, Tstator)
      - 3 个铜损物理特征 (i_sq_sum, copper_loss_cumsum, i_d_sq)
      - 3 个功率特征 (p_elec, p_mech, p_heat)
      - 4 个热/交互/铁损特征 (cooling_proxy, torque_i_interact, iron_loss_proxy, i_sq_sum_lag_50)

    所有特征均按 profile_id 分组计算, 避免跨工况泄漏。
    """
    df_out = df.copy()

    # ---- Step 1: 物理派生特征 ----
    # 电流
    df_out['i_sq_sum'] = df_out['i_d']**2 + df_out['i_q']**2
    df_out['i_d_sq'] = df_out['i_d']**2

    # 功率
    df_out['p_elec'] = df_out['u_d'] * df_out['i_d'] + df_out['u_q'] * df_out['i_q']
    omega = df_out['motor_speed'] * (2 * np.pi / 60)
    df_out['p_mech'] = df_out['torque'] * omega
    df_out['p_heat'] = df_out['p_elec'] - df_out['p_mech']

    # 散热
    df_out['delta_T'] = df_out['Tstator'] - df_out['ambient']
    df_out['cooling_proxy'] = df_out['delta_T'] * df_out['motor_speed']

    # 铁损
    df_out['i_magnitude'] = np.sqrt(df_out['i_d']**2 + df_out['i_q']**2)
    df_out['iron_loss_proxy'] = df_out['motor_speed'] * df_out['i_magnitude']

    # 交互
    df_out['torque_i_interact'] = df_out['torque'] * df_out['i_magnitude']

    # 铜损累积 (per profile)
    df_out['copper_loss_cumsum'] = df_out.groupby('profile_id')['i_sq_sum'].cumsum()

    # 铜损长滞后 (lag=50, per profile)
    df_out['i_sq_sum_lag_50'] = df_out.groupby('profile_id')['i_sq_sum'].shift(50)

    # ---- Step 2: 时间特征 (per profile, 无泄漏) ----
    # NARX: 目标变量 lag
    df_out['Tstator_lag_1'] = df_out.groupby('profile_id')['Tstator'].shift(1)
    df_out['Tstator_lag_2'] = df_out.groupby('profile_id')['Tstator'].shift(2)
    df_out['Tstator_lag_5'] = df_out.groupby('profile_id')['Tstator'].shift(5)
    df_out['Trotor_lag_1'] = df_out.groupby('profile_id')['Trotor'].shift(1)
    df_out['Trotor_lag_2'] = df_out.groupby('profile_id')['Trotor'].shift(2)
    df_out['Trotor_lag_5'] = df_out.groupby('profile_id')['Trotor'].shift(5)

    # EWMA: 超长热惯性 (span=50 替代原来的短span)
    shifted = df_out.groupby('profile_id')['Tstator'].shift(1)
    df_out['Tstator_ewma_span_50'] = shifted.groupby(df_out['profile_id']).transform(
        lambda x: x.ewm(span=50, min_periods=1).mean()
    )

    # ---- Step 3: 定义最终 20 特征列 ----
    final_20 = [
        # 时间 (3)
        'Tstator_lag_1', 'Tstator_lag_2', #'Tstator_ewma_span_50',
        'Trotor_lag_1', 'Trotor_lag_2',
        # 原始基础 (7, 排除 ambient)
        'i_d', 'i_q', 'u_d', 'u_q', 'motor_speed', 'torque',
        # 铜损 (3)
        # 'i_sq_sum',  'i_d_sq',
        # 'copper_loss_cumsum',
        # # 功率 (3)
        # 'p_elec', 'p_mech', 'p_heat',
        # # 热/交互/铁损 (4)
        # 'cooling_proxy', 'torque_i_interact', 'iron_loss_proxy', 
        # 'i_sq_sum_lag_50',
    ]

    # 填充 NaN (序列起始位置没有足够历史)
    df_out = df_out.fillna(0)

    if verbose:
        print(f"精选特征工程完成: {len(final_20)} 个特征")

    return df_out, final_20


# ==========================================
# 5. 统一评估函数
# ==========================================

def evaluate_model(y_true, y_pred, split_name="Test", verbose=True):
    """
    计算并返回 MAE 和 RMSE。
    """
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)

    if verbose:
        print(f"{split_name} RMSE: {rmse:.4f} °C")
        print(f"{split_name} MAE:  {mae:.4f} °C")

    return {'RMSE': rmse, 'MAE': mae}


# ==========================================
# 5. FLOPs 估算
# ==========================================

def estimate_linear_model_flops(n_features):
    """
    线性模型 (OLS, Ridge, Lasso) 推理 FLOPs:
    y = X @ w + b
    每个样本: n_features 次乘法 + (n_features-1) 次加法 + 1 次加法(bias) ≈ 2*n_features
    """
    return 2 * n_features


def estimate_mlp_flops(layer_sizes):
    """
    MLP 推理 FLOPs 估算:
    每层: inputs × outputs 次乘法 + outputs 次加法 + outputs 次激活函数
    激活函数 (ReLU) 计为 1 FLOP

    layer_sizes: [n_input, n_hidden1, n_hidden2, ..., n_output]
    """
    total_flops = 0
    for i in range(len(layer_sizes) - 1):
        n_in = layer_sizes[i]
        n_out = layer_sizes[i + 1]
        # 矩阵乘法: n_in * n_out 次乘法, (n_in-1) * n_out 次加法 ≈ 2 * n_in * n_out
        total_flops += 2 * n_in * n_out
        # 激活函数: n_out flops
        total_flops += n_out
    return total_flops


def estimate_tcn_flops(input_size, num_channels, kernel_size, seq_len):
    """
    TCN 推理 FLOPs 估算 (per sample):
    每层 TemporalBlock:
      - Conv1d: 2 * in_ch * out_ch * kernel_size * seq_len
      - Conv1d (second): 2 * out_ch * out_ch * kernel_size * seq_len
      - 1×1 conv (downsample, if needed): 2 * in_ch * out_ch * seq_len
      - ReLU: 2 * out_ch * seq_len
      - Chomp1d: 0 FLOPs (just slicing)
    """
    total_flops = 0
    num_levels = len(num_channels)
    for i in range(num_levels):
        in_ch = input_size if i == 0 else num_channels[i - 1]
        out_ch = num_channels[i]
        # Conv1
        total_flops += 2 * in_ch * out_ch * kernel_size * seq_len
        # Chomp1 + ReLU + Dropout (ReLU only)
        total_flops += out_ch * seq_len
        # Conv2
        total_flops += 2 * out_ch * out_ch * kernel_size * seq_len
        # Chomp2 + ReLU + Dropout
        total_flops += out_ch * seq_len
        # Downsample if needed
        if in_ch != out_ch:
            total_flops += 2 * in_ch * out_ch * seq_len
        # Final ReLU
        total_flops += out_ch * seq_len
    # Final FC layer
    total_flops += 2 * num_channels[-1] * 1
    return total_flops


def estimate_lstm_flops(input_size, hidden_size, num_layers, seq_len):
    """
    LSTM 推理 FLOPs 估算 (per sample):
    每个 LSTM 单元有 4 个门, 每个门:
      - W @ x: input_size * hidden_size
      - U @ h: hidden_size * hidden_size
      - bias: hidden_size
    总计每层: 4 * (2 * input_size * hidden_size + 2 * hidden_size * hidden_size + hidden_size)
    乘以 seq_len
    """
    per_layer_per_step = 4 * (2 * input_size * hidden_size + 2 * hidden_size * hidden_size + hidden_size)
    total = num_layers * per_layer_per_step * seq_len
    # 第一层输入是 input_size, 后续层输入是 hidden_size
    if num_layers > 1:
        per_extra_layer = 4 * (2 * hidden_size * hidden_size + 2 * hidden_size * hidden_size + hidden_size)
        total = per_layer_per_step * seq_len + (num_layers - 1) * per_extra_layer * seq_len
    # Final FC
    total += 2 * hidden_size * 1
    return total


def estimate_tree_flops(model):
    """
    决策树/随机森林/GBDT 推理 FLOPs 估算:
    每个样本经过每棵树的路径深度次比较, 每次比较 1 FLOP
    总计: n_trees × avg_depth
    """
    if hasattr(model, 'estimators_'):
        # Random Forest
        total = 0
        for tree in model.estimators_:
            depth = tree.tree_.max_depth if hasattr(tree, 'tree_') else 15
            total += depth
        return total
    elif hasattr(model, 'booster_'):
        # LightGBM
        return model.booster_.num_trees() * 10  # 平均深度近似
    return 0


def calculate_flops(model, model_type, **kwargs):
    """
    统一 FLOPs 计算接口。

    参数:
        model: 训练好的模型对象
        model_type: 'linear' | 'mlp' | 'tcn' | 'lstm' | 'rf' | 'lgbm'
        **kwargs: 模型特定的参数

    返回:
        flops_per_sample: 每个样本的推理 FLOPs
        total_params: 模型参数数量
    """
    if model_type == 'linear':
        n_features = kwargs.get('n_features', 8)
        flops = estimate_linear_model_flops(n_features)
        params = n_features + 1  # weights + bias
    elif model_type == 'ridge':
        n_features = kwargs.get('n_features', 8)
        flops = estimate_linear_model_flops(n_features)
        params = n_features + 1
    elif model_type == 'mlp':
        layer_sizes = kwargs.get('layer_sizes', [])
        flops = estimate_mlp_flops(layer_sizes) if layer_sizes else 0
        params = sum(layer_sizes[i] * layer_sizes[i+1] + layer_sizes[i+1]
                     for i in range(len(layer_sizes) - 1)) if layer_sizes else 0
    elif model_type == 'tcn':
        flops = estimate_tcn_flops(
            kwargs.get('input_size', 8),
            kwargs.get('num_channels', [256, 64]),
            kwargs.get('kernel_size', 3),
            kwargs.get('seq_len', 100)
        )
        # TCN params from PyTorch model
        model_obj = kwargs.get('model_obj', None)
        if model_obj is not None:
            params = sum(p.numel() for p in model_obj.parameters())
        else:
            params = 0
    elif model_type == 'lstm':
        flops = estimate_lstm_flops(
            kwargs.get('input_size', 8),
            kwargs.get('hidden_size', 64),
            kwargs.get('num_layers', 2),
            kwargs.get('seq_len', 100)
        )
        model_obj = kwargs.get('model_obj', None)
        if model_obj is not None:
            params = sum(p.numel() for p in model_obj.parameters())
        else:
            params = 0
    elif model_type == 'rf':
        flops = estimate_tree_flops(model)
        if hasattr(model, 'estimators_'):
            params = sum(t.tree_.node_count for t in model.estimators_)
        else:
            params = 0
    elif model_type == 'lgbm':
        flops = estimate_tree_flops(model)
        params = model.booster_.num_trees() * 31  # 平均叶子数近似
    else:
        flops = 0
        params = 0

    return flops, params


# ==========================================
# 6. 模型大小测量
# ==========================================

def measure_model_size(model, model_path=None):
    """
    测量模型的磁盘占用和内存占用。

    参数:
        model: 模型对象 (sklearn pipeline, PyTorch nn.Module, 等)
        model_path: .pkl 或 .pth 文件路径 (用于测量磁盘大小)

    返回:
        dict: {'disk_size_bytes': int, 'disk_size_kb': float,
               'memory_size_bytes': int, 'memory_size_kb': float}
    """
    result = {'disk_size_bytes': 0, 'disk_size_kb': 0.0,
              'memory_size_bytes': 0, 'memory_size_kb': 0.0}

    # 磁盘大小
    if model_path and os.path.exists(model_path):
        disk_size = os.path.getsize(model_path)
        result['disk_size_bytes'] = disk_size
        result['disk_size_kb'] = disk_size / 1024.0

    # 内存占用 (通过 pickle 序列化估算)
    try:
        serialized = pickle.dumps(model)
        result['memory_size_bytes'] = len(serialized)
        result['memory_size_kb'] = len(serialized) / 1024.0
    except Exception as e:
        print(f"  警告: 无法序列化模型测量内存: {e}")

    return result


def measure_pytorch_model_size(model, model_path=None):
    """
    测量 PyTorch 模型的磁盘占用和内存占用。

    参数:
        model: nn.Module
        model_path: .pth 文件路径

    返回:
        dict: 模型大小信息
    """
    import torch
    result = {'disk_size_bytes': 0, 'disk_size_kb': 0.0,
              'memory_size_bytes': 0, 'memory_size_kb': 0.0,
              'num_parameters': 0}

    # 参数数量
    num_params = sum(p.numel() for p in model.parameters())
    result['num_parameters'] = num_params

    # 内存占用 (参数 × 4 bytes for float32)
    param_memory = num_params * 4
    buffer_memory = sum(b.numel() * 4 for b in model.buffers())
    result['memory_size_bytes'] = param_memory + buffer_memory
    result['memory_size_kb'] = result['memory_size_bytes'] / 1024.0

    # 磁盘大小
    if model_path and os.path.exists(model_path):
        result['disk_size_bytes'] = os.path.getsize(model_path)
        result['disk_size_kb'] = result['disk_size_bytes'] / 1024.0

    return result


# ==========================================
# 7. 结果记录与输出
# ==========================================

def print_model_summary(model_name, metrics, flops_info, size_info):
    """打印单个模型的完整评估摘要"""
    print(f"\n{'='*60}")
    print(f"  模型: {model_name}")
    print(f"{'='*60}")
    print(f"  Test RMSE: {metrics.get('RMSE', 'N/A'):.4f} °C")
    print(f"  Test MAE:  {metrics.get('MAE', 'N/A'):.4f} °C")
    if 'Val_RMSE' in metrics:
        print(f"  Val  RMSE: {metrics.get('Val_RMSE', 'N/A'):.4f} °C")
    if 'Train_RMSE' in metrics:
        print(f"  Train RMSE: {metrics.get('Train_RMSE', 'N/A'):.4f} °C")
    print(f"  FLOPs/sample: {flops_info.get('flops_per_sample', 0):,.0f}")
    print(f"  参数量: {flops_info.get('total_params', 0):,}")
    print(f"  磁盘大小: {size_info.get('disk_size_kb', 0):.1f} KB")
    print(f"  内存占用: {size_info.get('memory_size_kb', 0):.1f} KB")
    print(f"{'='*60}")


def save_results_to_json(all_results, output_path="model_comparison_results.json"):
    """保存所有模型结果到 JSON 文件"""
    # 转换 numpy 类型为 Python 原生类型
    def convert(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        elif isinstance(obj, (np.floating,)):
            return float(obj)
        elif isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert(v) for v in obj]
        return obj

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(convert(all_results), f, indent=2, ensure_ascii=False)
    print(f"\n所有模型结果已保存至: {output_path}")


def print_comparison_table(all_results):
    """打印所有模型的对比表格"""
    print(f"\n{'='*100}")
    print(f"  模型对比总表")
    print(f"{'='*100}")
    print(f"{'模型':<15} {'Test RMSE':>10} {'Test MAE':>10} {'FLOPs':>12} {'参数量':>10} {'磁盘(KB)':>10} {'内存(KB)':>10}")
    print(f"{'-'*15} {'-'*10} {'-'*10} {'-'*12} {'-'*10} {'-'*10} {'-'*10}")

    for name, result in all_results.items():
        metrics = result.get('metrics', {})
        flops = result.get('flops', {})
        size = result.get('size', {})

        print(f"{name:<15} "
              f"{metrics.get('RMSE', 0):>10.4f} "
              f"{metrics.get('MAE', 0):>10.4f} "
              f"{flops.get('flops_per_sample', 0):>12,.0f} "
              f"{flops.get('total_params', 0):>10,} "
              f"{size.get('disk_size_kb', 0):>10.1f} "
              f"{size.get('memory_size_kb', 0):>10.1f}")

    print(f"{'='*100}")

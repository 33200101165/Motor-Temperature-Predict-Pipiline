"""
特征工程指标计算与分析
======================
基于 FeatureChoose.py 的方法，对所有构造特征计算:
  1. Pearson 相关系数 (线性相关)
  2. Spearman 秩相关系数 (单调相关)
  3. 互信息 Mutual Information (一般依赖)
  4. MIC (最大信息系数, 捕获任意关系)

并根据电机温度预测目标给出特征筛选建议。
"""

import pandas as pd
import numpy as np
from sklearn.feature_selection import mutual_info_regression
from sklearn.metrics import mutual_info_score
import warnings
warnings.filterwarnings('ignore')

from feature_engineering import (
    add_heat_loss_features,
    create_ewma_features,
    create_narx_features,
    BASE_FEATURE_COLS, TARGET_COL
)

# ==========================================
# 纯 Python MIC 实现 (替代 minepy)
# ==========================================
def compute_mic(x, y, n_bins_max=30, B_ratio=0.6):
    """
    计算 Maximal Information Coefficient (MIC).

    MIC = max_{nx*ny < B} { I(x,y; nx,ny) / log(min(nx, ny)) }

    其中 B = n^B_ratio, n 为样本数。

    实现参考: Reshef et al. "Detecting Novel Associations in Large Data Sets" (2011)
    """
    n = len(x)
    B = max(int(n ** B_ratio), 4)

    # 对数据进行百分位数分箱
    mic_max = 0.0

    # 搜索不同分辨率网格
    for nx in range(2, min(n_bins_max + 1, B // 2 + 1)):
        max_ny = min(n_bins_max, B // nx)
        for ny in range(2, max_ny + 1):
            # 百分位数分箱
            try:
                x_bins = np.percentile(x, np.linspace(0, 100, nx + 1))
                y_bins = np.percentile(y, np.linspace(0, 100, ny + 1))

                # 去除重复边界
                x_bins = np.unique(x_bins)
                y_bins = np.unique(y_bins)

                if len(x_bins) < 2 or len(y_bins) < 2:
                    continue

                x_discrete = np.digitize(x, x_bins[:-1], right=True)
                y_discrete = np.digitize(y, y_bins[:-1], right=True)

                mi = mutual_info_score(x_discrete, y_discrete)
                norm = np.log(min(len(x_bins) - 1, len(y_bins) - 1))

                if norm > 0:
                    mic_value = mi / norm
                    if mic_value > mic_max:
                        mic_max = mic_value
            except Exception:
                continue

    return min(mic_max, 1.0)  # MIC 应在 [0, 1] 范围内

# ==========================================
# 1. 数据加载
# ==========================================
print("加载数据...")
df = pd.read_csv("ipmsm_torque_dq_dataset.csv")
print(f"原始数据: {df.shape[0]} 行, {df['profile_id'].nunique()} 个 profile")

# ==========================================
# 2. 构造全部特征
# ==========================================

# 2a. 热损失物理特征
print("\n构造物理特征...")
df, phys_cols = add_heat_loss_features(df, BASE_FEATURE_COLS)
extended_cols = BASE_FEATURE_COLS + phys_cols

# 2b. EWMA 时间特征
print("构造 EWMA 时间特征...")
df, ewma_cols = create_ewma_features(df, extended_cols, TARGET_COL, spans=[1, 5, 10, 20, 50])

# 2c. NARX 时间特征
print("构造 NARX 时间特征...")
df, all_feature_cols = create_narx_features(df, ewma_cols, TARGET_COL, lags=5)

# 去除 fillna(0) 导致的序列起始行（值为0的时间特征没有意义）
# 但保留所有行以匹配原始 FeatureChoose.py 的逻辑
print(f"\n全部特征列 ({len(all_feature_cols)} 个):")
for i, col in enumerate(all_feature_cols):
    print(f"  [{i+1:2d}] {col}")

y = df[TARGET_COL].values.ravel()

# ==========================================
# 3. 计算四项指标
# ==========================================
print(f"\n{'='*60}")
print("开始计算特征相关性指标...")
print(f"{'='*60}")

# 3a. Pearson 相关系数 (线性)
print("\n[1/4] 计算 Pearson 相关系数...")
pearson_corr = df[all_feature_cols].corrwith(pd.Series(y), method="pearson").abs()

# 3b. Spearman 秩相关系数 (单调)
print("[2/4] 计算 Spearman 秩相关系数...")
spearman_corr = df[all_feature_cols].corrwith(pd.Series(y), method="spearman").abs()

# 3c. 互信息 (一般依赖, 可捕获非线性关系)
print("[3/4] 计算 Mutual Information...")
mi = mutual_info_regression(df[all_feature_cols].values, y, random_state=42)
mi_series = pd.Series(mi, index=all_feature_cols)

# 3d. MIC (最大信息系数, 最通用的依赖度量)
# MIC 计算量大，对大型数据采样以加速（取前 3000 行）
print("[4/4] 计算 MIC (Maximal Information Coefficient)...")
sample_n = min(3000, len(df))
df_sample = df.sample(n=sample_n, random_state=42)
y_sample = df_sample[TARGET_COL].values.ravel()

mic_values = []
for i, col in enumerate(all_feature_cols):
    x_sample = df_sample[col].values
    # 去除 NaN
    mask = ~(np.isnan(x_sample) | np.isnan(y_sample))
    if mask.sum() > 10:
        mic_val = compute_mic(x_sample[mask], y_sample[mask])
    else:
        mic_val = 0.0
    mic_values.append(mic_val)
    if (i + 1) % 5 == 0:
        print(f"  MIC 进度: {i+1}/{len(all_feature_cols)}")

mic_series = pd.Series(mic_values, index=all_feature_cols)

# ==========================================
# 4. 汇总结果
# ==========================================
print(f"\n{'='*80}")
print("特征指标汇总表（按 MIC 降序排列）")
print(f"{'='*80}")

res = pd.DataFrame({
    "Pearson": pearson_corr,
    "Spearman": spearman_corr,
    "MutualInfo": mi_series,
    "MIC": mic_series
})

# 按 MIC 降序排列
res_sorted = res.sort_values("MIC", ascending=False)

# 打印完整表格
pd.set_option('display.max_rows', 100)
pd.set_option('display.width', 120)
pd.set_option('display.float_format', '{:.4f}'.format)
print(res_sorted)

# ==========================================
# 5. 特征分类统计
# ==========================================
print(f"\n{'='*80}")
print("按特征类别统计")
print(f"{'='*80}")

categories = {
    '原始电气特征': ['i_d', 'i_q', 'u_d', 'u_q'],
    '原始机械/热特征': ['motor_speed', 'torque', 'ambient', 'Tstator'],
    '电流平方/铜损': ['i_sq_sum', 'i_magnitude', 'i_d_sq', 'i_q_sq'],
    '功率特征': ['p_elec', 'p_elec_d', 'p_elec_q', 'p_mech', 'p_heat', 'loss_ratio'],
    '铁损/转速': ['iron_loss_proxy', 'speed_sq'],
    '散热特征': ['delta_T', 'cooling_proxy', 'u_magnitude'],
    '累积/变化特征': ['copper_loss_cumsum', 'copper_loss_ewma', 'p_elec_diff', 'torque_diff'],
    '交互特征': ['torque_i_interact'],
    'EWMA 时间特征': [c for c in all_feature_cols if 'ewma' in c.lower()],
    'NARX 时间特征': [c for c in all_feature_cols if c.startswith('Trotor_lag')],
}

for cat_name, cat_cols in categories.items():
    # 只保留实际存在的列
    existing = [c for c in cat_cols if c in res_sorted.index]
    if existing:
        cat_data = res_sorted.loc[existing]
        print(f"\n--- {cat_name} ({len(existing)} 个) ---")
        print(f"  MIC 均值: {cat_data['MIC'].mean():.4f}, "
              f"Pearson 均值: {cat_data['Pearson'].mean():.4f}, "
              f"MutualInfo 均值: {cat_data['MutualInfo'].mean():.4f}")
        print(f"  Top-3 MIC: {cat_data['MIC'].nlargest(3).to_dict()}")

# ==========================================
# 6. 特征筛选建议
# ==========================================
print(f"\n{'='*80}")
print("特征筛选建议（基于 MIC + Pearson + 冗余度分析）")
print(f"{'='*80}")

# 高 MIC (>0.5): 强相关, 保留
high_mic = res_sorted[res_sorted['MIC'] > 0.5].index.tolist()
# 中 MIC (0.2-0.5): 中度相关, 考虑保留
mid_mic = res_sorted[(res_sorted['MIC'] > 0.2) & (res_sorted['MIC'] <= 0.5)].index.tolist()
# 低 MIC (<0.2): 弱相关, 可考虑删除
low_mic = res_sorted[res_sorted['MIC'] <= 0.2].index.tolist()

print(f"\n★ 高相关特征 (MIC > 0.5, 共 {len(high_mic)} 个): 强烈建议保留")
for c in high_mic:
    print(f"    {c}: MIC={res_sorted.loc[c, 'MIC']:.4f}, Pearson={res_sorted.loc[c, 'Pearson']:.4f}")

print(f"\n◆ 中等相关特征 (0.2 < MIC ≤ 0.5, 共 {len(mid_mic)} 个): 建议保留, 可进一步分析冗余")
for c in mid_mic:
    print(f"    {c}: MIC={res_sorted.loc[c, 'MIC']:.4f}, Pearson={res_sorted.loc[c, 'Pearson']:.4f}")

print(f"\n▲ 低相关特征 (MIC ≤ 0.2, 共 {len(low_mic)} 个): 可考虑删除")
for c in low_mic:
    print(f"    {c}: MIC={res_sorted.loc[c, 'MIC']:.4f}, Pearson={res_sorted.loc[c, 'Pearson']:.4f}")

# 特征冗余分析: 识别高度相关的特征对
print(f"\n{'='*80}")
print("特征冗余分析（Pearson > 0.95 的高相关特征对）")
print(f"{'='*80}")

corr_matrix = df[all_feature_cols].corr(method='pearson')
high_corr_pairs = []
for i in range(len(all_feature_cols)):
    for j in range(i + 1, len(all_feature_cols)):
        if abs(corr_matrix.iloc[i, j]) > 0.95:
            high_corr_pairs.append((
                all_feature_cols[i], all_feature_cols[j],
                corr_matrix.iloc[i, j]
            ))

if high_corr_pairs:
    print(f"发现 {len(high_corr_pairs)} 对高度冗余特征 (Pearson > 0.95):")
    for f1, f2, corr in sorted(high_corr_pairs, key=lambda x: -abs(x[2])):
        # 保留 MIC 更高的那个
        mic1, mic2 = res_sorted.loc[f1, 'MIC'], res_sorted.loc[f2, 'MIC']
        keep = f1 if mic1 >= mic2 else f2
        drop = f2 if mic1 >= mic2 else f1
        print(f"  {f1} <-> {f2}: r={corr:.4f} → 建议保留 [{keep}] (MIC={max(mic1,mic2):.4f}), 可删除 [{drop}] (MIC={min(mic1,mic2):.4f})")
else:
    print("未发现 Pearson > 0.95 的冗余特征对。")

# ==========================================
# 7. 滞后相关性分析 (Lag Correlation / Cross-Correlation)
# ==========================================
print(f"\n{'='*80}")
print("滞后相关性分析 (Lag Correlation)")
print(f"{'='*80}")
print("""
原理: 对每个特征 X, 计算 corr( X(t - lag), Y(t) ) 在不同 lag 下的值。
这可以揭示:
  - 特征的预测能力是否存在时间延迟 (如铜损需要时间才能转化为温升)
  - 最优的滞后阶数 (用于指导 NARX/sliding window 的窗口大小)
  - 哪些特征具有"超前"预测能力 (lag > 0 时相关性反而更高)
""")

# 使用原始特征（未添加 EWMA/NARX 时间特征，避免目标泄漏）
# 重新加载原始数据 + 物理特征
print("重新准备数据 (原始特征 + 物理特征，无时间特征)...")
df_lag = pd.read_csv("ipmsm_torque_dq_dataset.csv")
df_lag, phys_cols = add_heat_loss_features(df_lag, BASE_FEATURE_COLS)
lag_feature_cols = BASE_FEATURE_COLS + phys_cols  # 28 个特征
print(f"待分析特征: {len(lag_feature_cols)} 个")

# 滞后阶数序列
LAGS = [0, 1, 2, 3, 5, 10, 20, 50, 100]

def compute_lag_correlation_per_profile(df, feature_col, target_col, lag):
    """
    在每个 profile 内部计算 X(t-lag) 与 Y(t) 的 Pearson 和 Spearman 相关系数，
    然后对各个 profile 的相关系数取加权平均（按样本量加权）。
    这样避免了跨 profile 的伪相关。
    """
    all_results = []  # [(pearson, spearman, weight), ...]

    for pid, group in df.groupby('profile_id'):
        x = group[feature_col].values
        y = group[target_col].values
        n = len(x)

        if n <= lag + 10:  # 序列太短，跳过
            continue

        # 构造滞后特征: X_shifted[t] = X[t - lag], 对应 Y[t]
        if lag == 0:
            x_shifted = x
            y_aligned = y
        else:
            x_shifted = x[:-lag]         # 去掉最后 lag 个 (因为移位后超出范围)
            y_aligned = y[lag:]          # 去掉前 lag 个 (没有对应的历史 X)

        ns = len(x_shifted)
        if ns < 10:
            continue

        # 去除常数序列 (std=0 会导致相关系数无定义)
        if np.std(x_shifted) < 1e-12 or np.std(y_aligned) < 1e-12:
            continue

        # Pearson
        p = np.corrcoef(x_shifted, y_aligned)[0, 1]

        # Spearman: 用秩次计算 Pearson (避免依赖 scipy)
        x_rank = np.argsort(np.argsort(x_shifted)).astype(float)
        y_rank = np.argsort(np.argsort(y_aligned)).astype(float)
        s = np.corrcoef(x_rank, y_rank)[0, 1]

        p_ok = not np.isnan(p)
        s_ok = not np.isnan(s)

        if p_ok or s_ok:
            all_results.append((
                abs(p) if p_ok else np.nan,
                abs(s) if s_ok else np.nan,
                ns
            ))

    if len(all_results) == 0:
        return np.nan, np.nan

    # 加权平均: 每个 profile 用自己的样本数, 分开算 Pearson 和 Spearman 的权重
    p_vals = np.array([r[0] for r in all_results if not np.isnan(r[0])])
    p_wts = np.array([r[2] for r in all_results if not np.isnan(r[0])], dtype=float)
    s_vals = np.array([r[1] for r in all_results if not np.isnan(r[1])])
    s_wts = np.array([r[2] for r in all_results if not np.isnan(r[1])], dtype=float)

    avg_pearson = np.average(p_vals, weights=p_wts / p_wts.sum()) if len(p_vals) > 0 else np.nan
    avg_spearman = np.average(s_vals, weights=s_wts / s_wts.sum()) if len(s_vals) > 0 else np.nan
    return avg_pearson, avg_spearman


# 对每个特征，在所有 lag 下计算滞后相关
print(f"\n计算 {len(lag_feature_cols)} 个特征 × {len(LAGS)} 个滞后阶数的相关性...")

lag_results = {}  # {feature_col: {lag: (pearson, spearman), ...}}
lag_summary = []  # 用于汇总表

for idx, feat in enumerate(lag_feature_cols):
    feat_lag_data = {}
    best_lag = 0
    best_pearson = 0.0

    for lag in LAGS:
        p, s = compute_lag_correlation_per_profile(df_lag, feat, TARGET_COL, lag)
        feat_lag_data[lag] = (p, s)
        if not np.isnan(p) and abs(p) > best_pearson:
            best_pearson = abs(p)
            best_lag = lag

    lag_results[feat] = feat_lag_data

    # 汇总
    lag0_p = feat_lag_data[0][0]
    lag_summary.append({
        'feature': feat,
        'lag0_Pearson': lag0_p,
        'best_lag': best_lag,
        'best_lag_Pearson': best_pearson,
        'lag_gain': best_pearson - (abs(lag0_p) if not np.isnan(lag0_p) else 0),
        'lag1_Pearson': feat_lag_data[1][0] if 1 in feat_lag_data else np.nan,
        'lag5_Pearson': feat_lag_data[5][0] if 5 in feat_lag_data else np.nan,
        'lag10_Pearson': feat_lag_data[10][0] if 10 in feat_lag_data else np.nan,
        'lag50_Pearson': feat_lag_data[50][0] if 50 in feat_lag_data else np.nan,
    })

    if (idx + 1) % 5 == 0:
        print(f"  进度: {idx+1}/{len(lag_feature_cols)}")

# ==========================================
# 7a. 滞后相关性汇总表
# ==========================================
lag_df = pd.DataFrame(lag_summary).set_index('feature')
lag_df_sorted = lag_df.sort_values('best_lag_Pearson', ascending=False)

print(f"\n滞后相关性汇总表（按最优滞后 Pearson 降序）")
print(f"{'='*110}")
print(f"{'特征':<24} {'Lag0.r':>8} {'最优Lag':>7} {'最优Lag.r':>10} {'Lag增量':>8} {'Lag1.r':>8} {'Lag5.r':>8} {'Lag10.r':>8} {'Lag50.r':>8}")
print(f"{'-'*110}")

for feat, row in lag_df_sorted.iterrows():
    def fmt(val, spec='.4f'):
        if pd.isna(val):
            return '     NaN'
        return f"{val:{spec}}"

    best_lag_str = f"{int(row['best_lag']):>7d}" if not pd.isna(row['best_lag']) else '     NaN'
    print(f"{feat:<24} "
          f"{fmt(row['lag0_Pearson']):>8} "
          f"{best_lag_str} "
          f"{fmt(row['best_lag_Pearson']):>10} "
          f"{fmt(row['lag_gain']):>8} "
          f"{fmt(row['lag1_Pearson']):>8} "
          f"{fmt(row['lag5_Pearson']):>8} "
          f"{fmt(row['lag10_Pearson']):>8} "
          f"{fmt(row['lag50_Pearson']):>8}")

# ==========================================
# 7b. 滞后相关性解读
# ==========================================
print(f"\n{'='*80}")
print("滞后相关性解读")
print(f"{'='*80}")

# 分类：lag增益为正的特征 (历史值比当前值更相关)
positive_gain = lag_df_sorted[lag_df_sorted['lag_gain'] > 0.05].index.tolist()
# 分类：无滞后增益的特征 (当前值即最佳)
no_gain = lag_df_sorted[abs(lag_df_sorted['lag_gain']) <= 0.05].index.tolist()
# 分类：负增益的特征 (当前值最佳，历史值相关性衰减)
negative_gain = lag_df_sorted[lag_df_sorted['lag_gain'] < -0.05].index.tolist()

print(f"\n★ 有滞后增益的特征 (lag > 0 时相关性反而更强, 共 {len(positive_gain)} 个):")
print("  这些特征的 历史值 比 当前值 更能预测转子温度 → 建议在建模时加入 lag 特征")
for feat in positive_gain:
    r = lag_df_sorted.loc[feat]
    print(f"    {feat}: lag=0 时 r={r['lag0_Pearson']:.4f}, "
          f"最优 lag={r['best_lag']} 时 r={r['best_lag_Pearson']:.4f} (增量 +{r['lag_gain']:.4f})")

print(f"\n◆ 无滞后增益的特征 (当前值即最佳, 共 {len(no_gain)} 个):")
print("  这些特征当前值已能充分预测, 无需额外 lag")
for feat in no_gain[:8]:  # 只展示前8个
    r = lag_df_sorted.loc[feat]
    print(f"    {feat}: lag=0 时 r={r['lag0_Pearson']:.4f}")
if len(no_gain) > 8:
    print(f"    ... 及其他 {len(no_gain) - 8} 个特征")

print(f"\n▲ 相关性快速衰减的特征 (历史值相关性明显下降, 共 {len(negative_gain)} 个):")
print("  这些特征只有当前值有用, 历史值几乎没有预测能力")
for feat in negative_gain[:8]:
    r = lag_df_sorted.loc[feat]
    print(f"    {feat}: lag=0 时 r={r['lag0_Pearson']:.4f}, "
          f"最优 lag={r['best_lag']} 时 r={r['best_lag_Pearson']:.4f}")
if len(negative_gain) > 8:
    print(f"    ... 及其他 {len(negative_gain) - 8} 个特征")

# ==========================================
# 7c. 逐特征详细滞后曲线 (Top-15 特征)
# ==========================================
print(f"\n{'='*80}")
print("Top-15 特征滞后衰减曲线")
print(f"{'='*80}")

top15_features = lag_df_sorted.head(15).index.tolist()

print(f"\n{'特征':<24} ", end="")
for lag in LAGS:
    print(f"lag={lag:<4d} ", end="")
print()

for feat in top15_features:
    print(f"{feat:<24} ", end="")
    for lag in LAGS:
        p, _ = lag_results[feat][lag]
        if np.isnan(p):
            print(f"{'NaN':>8} ", end="")
        else:
            # 用柱状图字符表示强度
            bar = '█' * min(int(abs(p) * 10), 8)
            print(f"{abs(p):.4f}  ", end="")
    print()

# ==========================================
# 8. 最终建议摘要
# ==========================================
print(f"\n{'='*80}")
print("决策建议摘要")
print(f"{'='*80}")
print("""
建议删除的特征类别:
  1. MIC < 0.15 且与目标几乎无关的特征
  2. 与其他特征 Pearson > 0.98 的高冗余特征（保留 MIC 更高的那个）
  3. 物理意义高度重叠的特征组中保留代表性最强的一个

建议保留的特征策略:
  方案A (精简): 仅保留 MIC > 0.3 的特征 + 去冗余 → 适合 MCU 部署 (10~15 特征)
  方案B (均衡): 保留 MIC > 0.15 的特征 + 去冗余 → 平衡精度与效率 (20~25 特征)
  方案C (全量): 保留所有特征 → 追求最高精度

注意:
  - Tstator (定子温度) 与 Trotor (转子温度) 高度耦合, 是最重要的特征
  - EWMA/NARX 时间特征通常 MIC 极高, 因为它们直接用历史 Trotor 编码
  - 累积特征 (copper_loss_cumsum) 可能因单调递增而与 Trotor 产生伪相关
  - 请根据上方具体数值决定最终删除/保留清单
""")

# 保存结果
res_sorted.to_csv("feature_analysis_results.csv")
print(f"\n结果已保存至: feature_analysis_results.csv")

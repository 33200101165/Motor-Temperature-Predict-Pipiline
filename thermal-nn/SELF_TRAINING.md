# Self-Training

## 概述

本文档记录了在开源 **Thermal Neural Network (TNN)** 基础上进行的自定义训练与测试实验，并对比了 OLS（Ordinary Least Squares）线性回归模型的性能。

实验使用 MotorCAD 电机热模型 ROM 数据集，目标是同时预测四个电机部件温度：

| 目标变量 | 英文名 | 说明 |
|----------|--------|------|
| 绕组温度 | `winding` | Stator winding temperature |
| 永磁体温度 | `pm` | Permanent magnet temperature |
| 轭部温度 | `yoke` | Stator yoke temperature |
| 齿部温度 | `tooth` | Stator tooth temperature |

## 背景：Thermal Neural Network (TNN)

TNN 由 Paderborn 大学提出（Kirchgässner et al., 2023），核心思想是将**集总参数热网络 (LPTN)** 与**神经网络**相结合：

- 三个子神经网络分别近似热参数：**热导** (thermal conductances)、**热容** (thermal capacitances)、**功率损耗** (power losses)
- 内层 ODE 求解器采用**显式欧拉法**离散化 LPTN 状态空间方程
- 端到端可微分，支持通过时间的反向传播 (BPTT)
- 相比纯黑箱模型，TNN 具有**物理可解释的状态量**

```
温度预测 = 上一时刻温度 + Δt × exp(C⁻¹) × (Σ热导 × 温差 + 功率损耗)
```

## 数据集

### 开源数据集 (原论文)

- 来源: [Kaggle - Electric Motor Temperature](https://www.kaggle.com/wkirgsn/electric-motor-temperature)
- 文件: `data/input/measures_v2.csv`
- 原始 TNN 示例使用

### 自定义数据集 (本实验)

- 文件: `data/input/leedrive_train_ROM2_dataset.csv` (训练集)
- 文件: `data/input/Leedrive_test_ROM_output.csv` (测试集)
- 输入特征: `torque`, `speed`, `HWJ_flowrate`, `HWJ_inletTemp`, `Vent_flowrate`, `Vent_inletTemp`
- 采样周期: 5 秒

## 实验文件说明

| 文件 | 功能 |
|------|------|
| `TNN_pytorch.ipynb` | 官方 PyTorch TNN 示例 notebook（开源基准） |
| `train_self_thermalnn.py` | 自定义 TNN 训练脚本 |
| `test_self_thermalnn.py` | 自定义 TNN 测试脚本（加载已训练模型，在 ROM 输出数据上推理） |
| `train_ols.py` | OLS / Ridge / Lasso 对比训练与评估脚本 |

## 实验一：Self-Training TNN (`train_self_thermalnn.py`)

### 配置

```python
target_cols = ["winding", "pm", "yoke", "tooth"]
temperature_cols = target_cols + ["HWJ_inletTemp", "Vent_inletTemp"]
test_profiles = [21, 25, 29]      # 3 个测试工况
train_profiles = 其余所有工况
sample_time = 5.0                 # 采样时间 5 秒
n_epochs = 1000                   # 训练轮数（LR 在第 75 轮衰减 50%）
tbptt_size = 512                  # 截断 BPTT 长度
learning_rate = 1e-3              # Adam 优化器
```

### 数据预处理

- 温度列归一化：除以 200 (°C)
- 非温度列归一化：除以各自最大绝对值

### 模型结构

TNN 核心 (`TNNCell`) 参数：

- 4 个目标温度 + 2 个输入温度 = 6 个温度节点
- 热导数量 = C(6, 2) = 15 条热通路
- 热导子网络: `Linear(F+4) → Sigmoid` (输出 15 维)
- 功率损耗子网络: `Linear(F+4) → 16 Tanh → Linear(4)`
- 可学习热容: 4 个参数 (初始化为 N(-9.2, 0.5))

### 训练策略

- **BPTT 截断**: 每次前向传播 512 步，隐藏状态 `.detach()` 断开计算图
- **样本权重**: 对同一 batch 内不同长度的 profile 进行 mask 加权
- **模型缓存**: 训练完成后保存 `data/models/tnn_jit_torch.pt`，再次运行直接加载避免重复训练

### 评估指标

对每个测试 profile 的每个目标温度计算：
- **MSE** (K²): 均方误差
- **Max absolute error** (K): 最大绝对误差
- **RMSE** (K): 均方根误差

## 实验二：TNN 模型测试 (`test_self_thermalnn.py`)

### 功能

加载训练好的 `tnn_jit_torch.pt` 模型，在独立的 ROM 输出测试集上推理。

### 测试流程

1. 加载 `Leedrive_test_ROM_output.csv`
2. 使用与训练一致的归一化参数
3. 构建 `(T, 1, F)` 输入张量（单工况，batch=1）
4. 初始隐藏状态 = 第一行真实温度
5. 去归一化后计算各指标

### 输出

- 控制台打印每个目标的 MSE / Max|Err| / RMSE
- 生成三类图像（保存至 `plots/`）:
  1. **`leedrive_test_comparison.png`**: 真实值 vs 预测值时间序列 (4 子图)
  2. **`leedrive_test_error.png`**: 预测误差随时间变化 (4 子图)
  3. **`leedrive_test_error_distribution.png`**: 误差分布直方图 (4 子图)

## 实验三：OLS 对比 (`train_ols.py`)

### 方法

使用经典线性回归模型作为性能基线，对比 TNN 的表现。

### 模型

| 模型 | 说明 |
|------|------|
| **OLS** | 普通最小二乘线性回归 |
| **Ridge** | L2 正则化，alpha 通过 GroupKFold CV (5-fold) 搜索 |
| **Lasso** | L1 正则化，MultiOutputRegressor 包装 |

### 特征工程


```
原始特征:
torque, speed, HWJ_flowrate, HWJ_inletTemp, Vent_flowrate, Vent_inletTemp

滞后特征 (捕捉时序依赖):
torque_lag_50, speed_lag_50
winding_lag_1, winding_lag_2
tooth_lag_1, tooth_lag_2
yoke_lag_1, yoke_lag_2
pm_lag_1, pm_lag_2
```

### 混合递归预测 (Hybrid Recursive Prediction)

OLS 等静态模型无法像 TNN 那样自带时序状态，因此设计了混合递归策略：

- **定子温度滞后 (winding/tooth/yoke)**: 使用**真实值**（定子可通过热敏电阻直接测量）
- **转子温度滞后 (pm)**: 使用**上一步预测值**（永磁体在转子上，运行时不可测）

```python
# 每步预测逻辑:
X[t, 定子lag]  ← 真实定子温度 (teacher forcing)
X[t, pm_lag]   ← 上一步 pm 预测值 (递归)
预测[t] ← model.predict(X[t])
pm_prev ← 预测[t, pm_idx]  # 滚存用于下一步
```

### 评估

对每个模型报告两种模式：
1. **Teacher-forcing**: 全部 lag 使用真实值 (baseline)
2. **Hybrid-recursive**: 定子用真实值，转子用预测值

## 对比分析

### 架构差异

| 维度 | TNN | OLS / Ridge / Lasso |
|------|-----|---------------------|
| **模型类别** | 灰箱 (物理+数据驱动) | 纯黑箱 (纯数据驱动) |
| **物理先验** | LPTN 热力学方程结构 | 无 |
| **时序建模** | 内建 ODE 求解器 | 依赖手工滞后特征 |
| **参数数量** | ~64 | 取决于特征维度 |
| **可解释性** | 高 (热导/热容/热损可提取) | 低 (线性系数可查但不具物理意义) |
| **递归预测** | 原生支持 | 需手动构造递归回路 |

### 预期结论

1. **TNN 应优于 OLS**: TNN 利用物理先验（热传导方程），以更少参数获得更好泛化
2. **Ridge/Lasso 可能接近 TNN**: 在数据充分且特征工程合理时，正则化线性模型也可达到较好精度
3. **递归 vs Teacher-forcing 差距**: OLS 从 teacher-forcing 切换到递归预测时误差会累积放大，而 TNN 原生支持递归
4. **物理可解释性**: 只有 TNN 能提供有物理意义的中间状态（如热导矩阵的热通路图）

## 运行方式

```bash
# 安装依赖
pip install -r requirements.txt

# 训练 TNN (自动跳过若已有模型)
python train_self_thermalnn.py

# 测试 TNN
python test_self_thermalnn.py

# 运行 OLS 对比
python train_ols.py
```

## 参考

- Kirchgässner, W., Wallscheid, O., & Böcker, J. (2023). Thermal neural networks: Lumped-parameter thermal modeling with state-space machine learning. *Engineering Applications of Artificial Intelligence*, 117, 105537.
- 开源仓库: [github.com/wkirgsn/thermal-nn](https://github.com/wkirgsn/thermal-nn)
- 原论文数据集: [Kaggle - Electric Motor Temperature](https://www.kaggle.com/wkirgsn/electric-motor-temperature)

# 电机温度预测模型训练

基于自生成数据集的永磁同步电机（IPMSM）定子温度（Tstator）和转子温度（Trotor）多目标预测模型训练仓库。

## 项目概述

本仓库基于自生成的电机运行数据集（`ipmsm_torque_dq_dataset.csv`），使用统一特征工程流水线和多种机器学习 / 深度学习方法，训练并对比电机温度预测模型的性能。预测目标为电机的**定子温度（Tstator）**和**转子温度（Trotor）**两个目标变量。

## 数据集

- **数据文件**: `ipmsm_torque_dq_dataset.csv`
- **原始特征** (7 个):
  - `i_d`, `i_q` — d-q 轴电流
  - `u_d`, `u_q` — d-q 轴电压
  - `motor_speed` — 电机转速
  - `torque` — 转矩
  - `ambient` — 环境温度
- **目标变量** (2 个): `Tstator`（定子温度）, `Trotor`（转子温度）
- **工况划分**: `profile_id` — 不同运行工况标识，用于 Group-level 数据集划分
- **测试工况**: profile_id = 81, 82, 83, 84 作为独立测试集

## 特征工程

所有模型共用 `feature_engineering.py` 中的统一特征工程流水线，包括：

### 物理特征（热损失建模）
- **铜损**: I²R，与 i_d² + i_q² 成正比
- **铁损**: 磁滞 + 涡流损耗，与转速和磁通量相关
- **电功率**: P_elec = u_d × i_d + u_q × i_q
- **机械功率**: P_mech = torque × ω
- **热平衡功率**: P_heat = P_elec - P_mech（净发热量）
- **散热驱动力**: Tstator - ambient（温差驱动对流散热）
- **铜损累积**: 按工况累积的铜损能量，模拟热累积效应

### 时间序列特征
- **EWMA（指数加权滑动平均）**: 捕捉近期趋势
- **NARX（带外源输入的非线性自回归）**: 利用历史目标值作为输入
- **滑动窗口（Sliding Window）**: 为 LSTM/TCN 构建序列输入

### 数据划分策略
- 按 `profile_id` 进行 Group-level 划分（确保相同工况的数据不被拆分到不同集合）
- 训练集 / 验证集: 80% / 20%（随机种子 42）
- 测试集: profile_id = 81, 82, 83, 84（固定工况，用于横向对比各模型泛化能力）

## 模型列表

| 模型 | 目录 | 类型 | 框架 | 特征策略 |
|------|------|------|------|----------|
| **OLS / Ridge / LASSO** | `OLS/` | 线性模型 | sklearn | 20 精选特征 |
| **Random Forest** | `RF/` | 集成树模型 | sklearn | 物理 + EWMA + NARX |
| **LightGBM** | `GBDT/` | 梯度提升树 | LightGBM | 物理 + EWMA + NARX |
| **MLP** | `MLP/` | 多层感知器 | sklearn | 物理 + EWMA + NARX |
| **LSTM** | `LSTM/` | 长短期记忆网络 | PyTorch | 物理特征 + 滑动窗口 |
| **TCN** | `TCN/` | 时间卷积网络 | PyTorch | 物理特征 + 滑动窗口 |

## 项目结构

```
PredictionModel/
├── ipmsm_torque_dq_dataset.csv   # 自生成电机运行数据集
├── feature_engineering.py         # 统一特征工程与评估模块
├── analyze_features.py            # 特征相关性分析工具
│
├── OLS/                           # 线性模型
│   ├── train_ols_20f.py           # 训练脚本
│   ├── ols_model_20f.pkl          # 训练好的 OLS 模型
│   ├── ridge_model_20f.pkl        # 训练好的 Ridge 模型
│   └── lasso_model_20f.pkl        # 训练好的 LASSO 模型
│
├── RF/                            # 随机森林
│   ├── train_rf.py                # 训练脚本
│   ├── rf_model.pkl               # 训练好的模型
│   └── rf_results.json            # 训练结果与指标
│
├── GBDT/                          # LightGBM
│   ├── train_lgb.py               # 训练脚本
│   ├── lgb_model.pkl              # 训练好的模型
│   └── lgb_results.json           # 训练结果与指标
│
├── MLP/                           # 多层感知器
│   ├── train_mlp.py               # 训练脚本
│   ├── mlp_model.pkl              # 训练好的模型
│   └── mlp_results.json           # 训练结果与指标
│
├── LSTM/                          # 长短期记忆网络
│   ├── train_lstm.py              # 训练脚本
│   ├── lstm_model.pth             # 训练好的模型权重
│   └── lstm_results.json          # 训练结果与指标
│
└── TCN/                           # 时间卷积网络
    ├── train_tcn.py               # 训练脚本
    ├── tcn_model.pth              # 训练好的模型权重
    └── tcn_results.json           # 训练结果与指标
```

## 统一评估指标

所有模型使用 `feature_engineering.py` 中的统一评估函数，确保实验对比的一致性：

| 指标 | 说明 |
|------|------|
| **MAE** | 平均绝对误差 |
| **RMSE** | 均方根误差 |
| **Model Size** | 模型大小（磁盘占用 + 内存占用） |
| **FLOPs** | 推理计算量估计 |

## 快速开始

### 环境依赖

```bash
pip install numpy pandas scikit-learn lightgbm torch matplotlib
```

### 训练模型

进入对应模型目录，运行训练脚本即可：

```bash
# OLS / Ridge / LASSO
python OLS/train_ols_20f.py

# Random Forest
python RF/train_rf.py

# LightGBM
python GBDT/train_lgb.py

# MLP
python MLP/train_mlp.py

# LSTM
python LSTM/train_lstm.py

# TCN
python TCN/train_tcn.py
```

> 所有训练脚本会自动从仓库根目录加载 `ipmsm_torque_dq_dataset.csv`，并调用 `feature_engineering.py` 中的统一数据划分与特征工程函数。

### 特征分析

```bash
python analyze_features.py
```

输出各构造特征与目标变量之间的 Pearson 相关系数、Spearman 秩相关系数、互信息（MI）和最大信息系数（MIC），辅助特征筛选。

## 设计原则

1. **统一流水线**: 所有模型共用 `feature_engineering.py` 中的数据加载、划分、特征工程和评估逻辑，保证对比公平
2. **Group-level 划分**: 按工况（profile_id）而非随机行划分数据集，避免同一工况的数据泄露
3. **固定测试集**: 使用相同的 4 个测试工况（81-84），使所有模型在完全一致的数据上评估泛化能力
4. **多样性对比**: 涵盖线性模型、树模型、MLP、LSTM、TCN 共 6 类方法，全面评估不同建模思路的效果

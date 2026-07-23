# Motor Temperature Prediction — Open Dataset Training

基于公开数据集 **"Electric Motor Temperature"** 进行**永磁同步电机（PMSM）温度预测**模型训练与评估。

## 项目概述

本仓库使用 Kaggle 上的公开电机温度数据集（`measures_v2.csv`），训练多种机器学习/深度学习模型，用于预测电机关键部件的运行温度。核心目标是在**嵌入式 MCU（微控制器）环境**下，利用有限传感器读数，实现对电机温度的实时、准确预测。

## 数据集

- **来源**: [Kaggle — Electric Motor Temperature](https://www.kaggle.com/datasets/wkirgsn/electric-motor-temperature)
- **文件**: `measures_v2.csv`（约 133 万行，~300 MB）
- **传感器列**（原始输入）:
  - `ambient` — 环境温度
  - `coolant` — 冷却液温度
  - `u_d`, `u_q` — d/q 轴电压
  - `i_d`, `i_q` — d/q 轴电流
  - `motor_speed` — 电机转速
  - `torque` — 扭矩
- **预测目标**（4 个温度）:
  - `stator_winding` — 定子绕组温度
  - `stator_tooth` — 定子齿部温度
  - `stator_yoke` — 定子轭部温度
  - `pm` — 永磁体（转子）温度
- **工况划分**: 通过 `profile_id` 字段区分不同运行工况（共 77 种 profile），测试集使用 `[60, 62, 74]` 三个 profile

## 项目结构

```
.
├── measures_v2.csv          # 原始数据集
├── PMSM EDA.ipynb           # 探索性数据分析（EDA）Notebook
├── knowDataset.ipynb        # 数据集理解与分析 Notebook
├── TNN_pytorch.ipynb        # PyTorch Temporal Neural Network 实现
├── feature_engineering.py   # 面向 MCU 部署的特征工程
├── analyze_features.py      # 特征相关性热力图分析
├── train_ols.py             # 普通最小二乘回归（全特征）
├── train_ols_20f.py         # 普通最小二乘回归（20 特征）
├── train_mlp.py             # 多层感知机（MLP）
├── train_lstm.py            # 长短期记忆网络（LSTM）
├── train_gru.py             # 门控循环单元（GRU）
├── train_tcn.py             # 时序卷积网络（TCN）
├── train_narxnet.py         # 非线性自回归外生网络（NARXNet）
└── plots/                   # 模型预测结果可视化输出
```

## 模型列表

| 模型 | 脚本 | 类型 | 说明 |
|------|------|------|------|
| **OLS** | `train_ols.py` / `train_ols_20f.py` | 线性回归 | 基线模型，验证特征线性可分性 |
| **MLP** | `train_mlp.py` | 全连接神经网络 | 固定架构，特征工程对齐 TNN，快速训练 |
| **LSTM** | `train_lstm.py` | 循环神经网络 | 捕获温度变化的长期依赖关系 |
| **GRU** | `train_gru.py` | 循环神经网络 | LSTM 的简化变体，参数更少 |
| **TCN** | `train_tcn.py` | 卷积神经网络 | 膨胀因果卷积，并行化时序建模 |
| **NARXNet** | `train_narxnet.py` | 非线性自回归网络 | 带外生输入的非线性自回归模型 |

## 设计约束

- **MCU 可行性**: 所有输入特征必须由 MCU 从可用传感器读数实时计算（无目标泄露）
- **测试集统一**: 对所有模型使用相同的测试 profiles `[60, 62, 74]`，确保公平对比
- **温度归一化**: 温度列统一除以 200（`TEMP_SCALE = 200.0`），对齐原始 TNN 实验设置

## 快速开始

### 环境依赖

```bash
pip install numpy pandas scikit-learn matplotlib torch seaborn jupyter
```

### 运行训练

```bash
# 线性基线
python train_ols.py

# 神经网络模型
python train_mlp.py

# 时序模型
python train_lstm.py
python train_gru.py
python train_tcn.py
python train_narxnet.py

# 特征分析
python analyze_features.py
python feature_engineering.py
```

训练完成后，预测结果图表将输出到 `plots/` 目录。

### Notebook 交互分析

```bash
jupyter notebook PMSM\ EDA.ipynb        # 数据集探索
jupyter notebook knowDataset.ipynb      # 深入了解数据
jupyter notebook TNN_pytorch.ipynb      # PyTorch 版时序网络
```

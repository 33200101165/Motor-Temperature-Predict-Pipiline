# Motor Temperature Prediction Pipeline

基于多源数据（Simulink 仿真、MotorCAD 热模型降阶、公开数据集）的永磁同步电机（PMSM/IPMSM）温度预测完整流水线，涵盖**数据生成 → 特征工程 → 模型训练 → 测试评估**全流程。

---

## 项目概览

```
┌─────────────────────────────────────────────────────────────────┐
│                     数据生成层 (Data Generation)                   │
│  PMSMDriveThermalExample   IPMSMTorqueDQExample   MotorcadROM   │
│   (开关热模型)               (直流热模型)          (ROM降阶热模型)   │
└──────────────────────────────┬──────────────────────────────────┘
                               │ CSV 数据集
                               ▼
┌─────────────────────────────────────────────────────────────────┐
│                     模型训练层 (Model Training)                    │
│  SelfDatasetPredict         OpenDatasetPredict    thermal-nn     │
│  (自生成数据集训练)          (公开数据集训练)     (SOTA复现与适配)   │
└─────────────────────────────────────────────────────────────────┘
```

---

## 目录结构

```
fgfPipeline/
│
├── PMSMDriveThermalExample/    # ① PMSM 热模型仿真 — 开关模型
│   ├── PMSMDriveThermalTrain.slx   # Simulink 训练仿真模型
│   ├── PMSMDriveThermalTest.slx    # Simulink 测试仿真模型
│   ├── PMSMDriveThermalData.m      # 电机参数配置脚本
│   ├── DatasetMake.m               # 批量数据集自动生成
│   └── pkl/                        # 预训练模型（实验性）
│
├── IPMSMTorqueDQExample/       # ② IPMSM DQ 转矩控制仿真 — 直流热模型
│   ├── IPMSMTorqueDQTrain.slx      # Simulink 训练仿真模型
│   ├── IPMSMTorqueDQTest.slx       # Simulink 测试仿真模型
│   ├── IPMSMTorqueDQData.m         # 参数配置与热参数
│   ├── DatasetMake.m               # 批量数据集生成（网格稳态 + 随机切换）
│   └── pkl/                        # 预训练模型（实验性）
│
├── MotorcadROM/                 # ③ MotorCAD 降阶热模型 (ROM) 仿真
│   ├── leedrive_train_ROM.slx      # 训练数据生成模型（含 ROM）
│   ├── Leedrive_test_ROM.slx       # 测试模型
│   ├── DatasetMake_leedrive_ROM.m  # 批量数据集生成
│   └── Run_Leedrive_test_ROM.m     # 测试运行脚本
│
├── SelfDatasetPredict/         # ④ 自生成数据集训练与对比
│   ├── ipmsm_torque_dq_dataset.csv # 主数据集
│   ├── feature_engineering.py      # 统一特征工程流水线
│   ├── analyze_features.py         # 特征相关性分析
│   ├── OLS/                        # 线性模型 (OLS / Ridge / LASSO)
│   ├── RF/                         # 随机森林
│   ├── GBDT/                       # LightGBM 梯度提升树
│   ├── MLP/                        # 多层感知器
│   ├── LSTM/                       # 长短期记忆网络
│   └── TCN/                        # 时间卷积网络
│
├── OpenDatasetPredict/         # ⑤ 公开数据集训练与对比
│   ├── measures_v2.csv             # Kaggle 公开数据集
│   ├── PMSM EDA.ipynb              # 探索性数据分析
│   ├── knowDataset.ipynb           # 数据集理解
│   ├── feature_engineering.py      # MCU 部署导向的特征工程
│   ├── analyze_features.py         # 特征相关性热力图
│   ├── train_mlp.py                # 多层感知机
│   ├── train_lstm.py               # LSTM 时序模型
│   ├── train_gru.py                # GRU 时序模型
│   ├── train_tcn.py                # TCN 时序模型
│   ├── train_narxnet.py            # NARXNet 非线性自回归网络
│   ├── train_ols.py / train_ols_20f.py  # OLS 线性基线
│   └── TNN_pytorch.ipynb           # TNN PyTorch 实现
│
└── thermal-nn/                  # ⑥ SOTA 模型复现与迁移适配
    ├── TNN_pytorch.ipynb           # 官方 TNN PyTorch 示例
    ├── train_self_thermalnn.py     # 自定义 TNN 训练脚本
    ├── test_self_thermalnn.py      # TNN 测试与可视化
    ├── NeuralOrdinaryDifferentialEq_torch.ipynb  # NODE 扩展
    ├── data/
    │   ├── input/                  # 数据集（公开 + 自生成）
    │   ├── models/                 # 训练好的 TorchScript 模型
    │   └── figures/                # 论文结果图表
    ├── img/topology.png            # TNN 拓扑结构图
    ├── SELF_TRAINING.md            # 自定义训练实验文档
    ├── CITATION.cff                # 论文引用信息
    └── LICENSE                     # 开源协议
```

---

## 各模块详解

### ① PMSMDriveThermalExample — 开关热模型

基于 **Simulink + Simscape Electrical** 的 PMSM 驱动系统热模型，使用**开关（switching）模型**模拟逆变器与电机的电-热耦合行为。

- **热模型类型**: 开关模型（Switching thermal model）
- **功能**: 在不同转速/负载工况下运行瞬态仿真，生成带温度标签的训练数据集
- **输出**: 定子温度、转子温度等关键热状态
- **使用**: MATLAB 中运行 `PMSMDriveThermalData.m` 加载参数 → `DatasetMake.m` 生成数据

### ② IPMSMTorqueDQExample — DQ 直流热模型

基于 **Simulink** 的 IPMSM DQ 坐标系转矩控制仿真，热模型采用**直流（DC/averaged）热模型**。

- **热模型类型**: 直流模型（DC thermal model）
- **控制方式**: DQ 解耦控制（id=0 控制）
- **工况覆盖**: 网格稳态（5×4 转速-转矩组合） + 随机阶跃切换
- **输出特征**: `i_d, i_q, u_d, u_q, motor_speed, torque, ambient, Tstator, Trotor, profile_id`
- **使用**: 修改 `IPMSMTorqueDQData.m` 参数 → 运行 `DatasetMake.m`

### ③ MotorcadROM — MotorCAD 降阶热模型

将 **MotorCAD** 详细热模型导入 Simulink，生成**降阶热模型（Reduced-Order Model, SROTM）**。降阶模型将详细热网络简化为状态空间形式，在保持较高精度的同时实现**快于实时**的仿真速度。

- **热模型类型**: MotorCAD 降阶 ROM（Reduced-Order Thermal Model）
- **输出部件温度**: 机壳 (Yoke)、永磁体 (Magnet)、绕组 (Winding)、齿部 (Tooth)
- **变化的常量参数**: 入口温度（20–30°C）、冷却液流量（1–5 L/min）
- **使用**: MATLAB 中运行 `DatasetMake_leedrive_ROM.m` → `Run_Leedrive_test_ROM.m`

> 三种 Simulink 仿真模型对应三种不同精度/速度权衡的热建模方式，可根据实际需求选择。

---

### ④ SelfDatasetPredict — 自生成数据集训练

基于 **IPMSMTorqueDQExample** 生成的数据集 (`ipmsm_torque_dq_dataset.csv`)，使用**统一特征工程流水线**训练并对比多种模型的温度预测性能。

| 目标 | 预测定子温度 (Tstator) 和转子温度 (Trotor) |
|------|-------------------------------------------|

#### 统一特征工程 (feature_engineering.py)

所有模型共享相同的特征工程与评估逻辑，确保实验对比公平：

- **物理特征**: 铜损 (I²R)、铁损、电功率、机械功率、热平衡功率、散热驱动力
- **时序特征**: EWMA（指数加权滑动平均）、NARX（历史目标自回归）、滑动窗口
- **数据划分**: 按 `profile_id` 进行 Group-level 划分，测试集固定为 profile 81-84
- **统一评估**: MAE、RMSE、Model Size、FLOPs

#### 模型对比矩阵

| 模型 | 类型 | 框架 | 特征策略 |
|------|------|------|----------|
| OLS / Ridge / LASSO | 线性模型 | scikit-learn | 20 精选特征 |
| Random Forest | 集成树 | scikit-learn | 物理 + EWMA + NARX |
| LightGBM | 梯度提升树 | LightGBM | 物理 + EWMA + NARX |
| MLP | 全连接网络 | scikit-learn | 物理 + EWMA + NARX |
| LSTM | 循环神经网络 | PyTorch | 物理 + 滑动窗口 |
| TCN | 时间卷积网络 | PyTorch | 物理 + 滑动窗口 |

---

### ⑤ OpenDatasetPredict — 公开数据集训练

基于 Kaggle 公开数据集 **"Electric Motor Temperature"** (~133 万行) 训练电机温度预测模型，面向 **MCU 嵌入式部署**约束。

| 目标 | 预测 4 个部件温度（定子绕组/齿部/轭部 + 永磁体） |
|------|--------------------------------------------------|

#### 模型列表

| 模型 | 类型 | 说明 |
|------|------|------|
| OLS (全特征 / 20 特征) | 线性回归 | 基线模型，验证线性可分性 |
| MLP | 全连接网络 | MCU 可部署架构 |
| LSTM | 循环网络 | 捕捉长时温度依赖 |
| GRU | 循环网络 | LSTM 简化变体，参数更少 |
| TCN | 卷积网络 | 膨胀因果卷积，并行化时序建模 |
| NARXNet | 自回归网络 | 非线性自回归 + 外生输入 |

#### 设计约束

- 所有特征必须可由 MCU 从传感器读数实时计算，杜绝目标泄露
- 测试集统一使用 profile `[60, 62, 74]`
- 温度归一化: `/200`，对齐 TNN 论文实验设置

---

### ⑥ thermal-nn — SOTA 模型复现与迁移适配

复现并适配 **Thermal Neural Network (TNN)**，该模型由 Paderborn 大学提出（Kirchgässner et al., 2023），发表于 *Engineering Applications of Artificial Intelligence*。

#### TNN 核心思想

TNN 将**集总参数热网络 (LPTN)** 与**神经网络**相结合，是一种**灰箱模型**：

```
┌─────────────┐    ┌─────────────┐    ┌─────────────┐
│ 热导子网络    │    │ 热容子网络    │    │ 功率损耗子网络 │
│ (MLP → G)   │    │ (MLP → C⁻¹) │    │ (MLP → P)   │
└──────┬──────┘    └──────┬──────┘    └──────┬──────┘
       │                  │                  │
       └──────────────────┼──────────────────┘
                          ▼
              ┌─────────────────────┐
              │  LPTN ODE 求解器     │
              │  dT/dt = C⁻¹·(G·ΔT + P) │
              │  显式欧拉离散化       │
              └──────────┬──────────┘
                         ▼
                   温度预测 T(t+1)
```

- **三个子网络**分别近似热导 (G)、热容 (C⁻¹)、功率损耗 (P)
- **内层 ODE 求解器**按显式欧拉法迭代求解 LPTN 状态空间方程
- **端到端可微分**，支持 BPTT (Backpropagation Through Time)
- **物理可解释**: 可提取热导矩阵、热容参数、功率损耗估计

#### 本仓库的贡献

| 工作 | 文件 | 说明 |
|------|------|------|
| **原论文复现** | `TNN_pytorch.ipynb` | 在公开数据集上复现 TNN |
| **自定义训练** | `train_self_thermalnn.py` | 在 MotorCAD ROM 数据集上训练 TNN |
| **模型测试** | `test_self_thermalnn.py` | 独立测试集推理 + 可视化 |
| **OLS 对比** | `train_ols.py` | 线性基线模型对比，验证 TNN 灰箱优势 |
| **NODE 扩展** | `NeuralOrdinaryDifferentialEq_torch.ipynb` | 神经 ODE 替代显式欧拉法的实验 |

#### 训练配置

```
目标温度: winding, pm, yoke, tooth（4 个部件）
温度节点: 6 个（4 目标 + 2 冷却液入口温度）
热导通路: 15 条（C(6,2) 全连接 LPTN）
训练轮数: 1000 epochs
BPTT 截断: 512 步
优化器: Adam (lr=1e-3, 第 75 epoch 衰减 50%)
参数量: ~64
```

---

## 三种热模型的对比

| 维度 | 开关模型 | DQ 直流模型 | MotorCAD ROM |
|------|----------|------------|--------------|
| **目录** | `PMSMDriveThermalExample` | `IPMSMTorqueDQExample` | `MotorcadROM` |
| **建模精度** | 高（开关细节） | 中（平均化） | 高（物理热网络） |
| **仿真速度** | 慢 | 中等 | 快于实时 |
| **参数获取** | 数据手册 | 数据手册 | MotorCAD 详细建模 |
| **适用场景** | 逆变器+电机联合分析 | 控制策略验证 | 热管理系统设计 |

---

## 建模方法全览

```
                    数据驱动程度 ──────────────────────────►
                    
白箱 (物理)          灰箱 (物理+数据)              黑箱 (纯数据)
    │                     │                            │
    │              ┌──────┴──────┐              ┌──────┴──────┐
    │              │   TNN       │              │  MLP/LSTM   │
    │              │ (thermal-nn)│              │  TCN/GRU    │
    │              └─────────────┘              │  NARXNet    │
    │                                           │  LightGBM   │
    │                                           │  RF/OLS     │
    │                                           └─────────────┘
Simulink          TNN = LPTN                    SelfDatasetPredict
热模型              + Neural Net                 OpenDatasetPredict
```

---

## 快速开始

### 数据生成（需 MATLAB/Simulink）

```matlab
% 开关模型
cd PMSMDriveThermalExample
run PMSMDriveThermalData.m
run DatasetMake.m

% DQ 直流模型
cd IPMSMTorqueDQExample
run DatasetMake.m

% MotorCAD ROM
cd MotorcadROM
run DatasetMake_leedrive_ROM.m
```

### 模型训练（需 Python 3.8+）

```bash
pip install numpy pandas scikit-learn lightgbm torch matplotlib seaborn jupyter

# 自生成数据集训练
cd SelfDatasetPredict
python OLS/train_ols_20f.py
python RF/train_rf.py
python GBDT/train_lgb.py
python MLP/train_mlp.py
python LSTM/train_lstm.py
python TCN/train_tcn.py

# 公开数据集训练
cd OpenDatasetPredict
python train_ols.py
python train_mlp.py
python train_lstm.py
python train_gru.py
python train_tcn.py

# TNN 训练与测试
cd thermal-nn
python train_self_thermalnn.py
python test_self_thermalnn.py
python train_ols.py    # OLS 对比基线
```

---

## 引用

TNN 论文与数据集：

```bibtex
@article{kirchgaessner_tnn_2023,
  title   = {Thermal neural networks: Lumped-parameter thermal modeling
             with state-space machine learning},
  journal = {Engineering Applications of Artificial Intelligence},
  volume  = {117},
  pages   = {105537},
  year    = {2023},
  doi     = {10.1016/j.engappai.2022.105537},
  author  = {Wilhelm Kirchgässner and Oliver Wallscheid and Joachim Böcker}
}

@misc{electric_motor_temp_kaggle,
  title     = {Electric Motor Temperature},
  url       = {https://www.kaggle.com/dsv/2161054},
  doi       = {10.34740/KAGGLE/DSV/2161054},
  publisher = {Kaggle},
  author    = {Wilhelm Kirchgässner and Oliver Wallscheid and Joachim Böcker},
  year      = {2021}
}
```

TNN 开源仓库: [github.com/wkirgsn/thermal-nn](https://github.com/wkirgsn/thermal-nn)

---

## 许可

各子模块遵循其原始许可协议。`thermal-nn/` 目录下的代码继承自 [wkirgsn/thermal-nn](https://github.com/wkirgsn/thermal-nn) 的 MIT 许可。

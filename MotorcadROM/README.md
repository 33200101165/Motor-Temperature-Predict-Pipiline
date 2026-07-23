# Models 目录说明

## 文件结构

```
models/
├── leedrive_train_ROM.slx      # 训练数据生成模型 (Train)
├── DatasetMake_leedrive_ROM.m  # 批量自动生成训练数据集脚本 (DatasetMake)
├── Leedrive_test_ROM.slx       # 测试模型 (Test)
└── Run_Leedrive_test_ROM.m     # 测试运行脚本
```

## 各文件用途

### 1. `leedrive_train_ROM.slx` — 训练数据生成

Simulink 模型，用于生成电机热仿真训练数据集。模型内部包含由 Motor-CAD 导入并降阶后的电机热模型（Reduced-Order Model, ROM），可在不同工况下运行瞬态温度仿真。

### 2. `DatasetMake_leedrive_ROM.m` — 自动批量生成数据集

配合 `leedrive_train_ROM.slx` 使用，自动遍历转速/转矩网格运行批量仿真，输出标准化 CSV 数据集。

**覆盖的工况类型：**
- **网格稳态** — 转矩 [10, 40, 70, 100] N·m × 转速 [-2000, 1000, 4000, 7000, 10000] rpm，每个工况运行 10000s
- **随机阶跃切换** — 在稳态工作点之间随机跳变，模拟动态工况

**变化的常量参数：** 入口温度（20–30°C）、冷却液流量（1–5 L/min）每 5 个工况轮换一次。

### 3. `Leedrive_test_ROM.slx` — 测试模型

Simulink 模型，用于测试/验证电机热模型。结构与训练模型类似，但面向单次推理和结果评估。

### 4. `Run_Leedrive_test_ROM.m` — 测试运行脚本

运行 `Leedrive_test_ROM.slx` 并导出仿真结果到 CSV 文件，默认仿真时长 16000s，每 5s 采样一次。输出包括 4 组节点温度、扭矩、转速、冷却液流量/温度等共 10 路信号。


## 电机热模型说明

仿真模型中涉及的电机热模型是通过 **Motor-CAD** 工具导入 Simulink 后生成的**降阶热模型（Reduced-Order Thermal Model, SROTM）**。该降阶模型将 Motor-CAD 中的详细热网络简化为状态空间形式，在保持较高精度的同时大幅提升仿真速度，可实现**快于实时**的仿真。

模型输出包括电机关键部件的瞬态温度：
- 机壳温度 (Yoke)
- 永磁体温度 (Magnet)
- 绕组温度 (Winding)
- 齿部温度 (Tooth)

## 快速使用

1. 在 MATLAB 中打开此目录
2. 运行 `DatasetMake_leedrive_ROM.m` 自动生成训练数据集
3. 运行 `Run_Leedrive_test_ROM.m` 生成测试数据集

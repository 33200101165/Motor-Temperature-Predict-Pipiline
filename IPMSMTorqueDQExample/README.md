# IPMSM Torque DQ 示例

基于 Simulink 的 IPMSM（内置式永磁同步电机）DQ 坐标系转矩控制仿真项目，用于生成训练/测试数据集并训练温度预测模型。

## 文件说明

| 文件 | 用途 |
|------|------|
| `IPMSMTorqueDQData.m` | **参数配置脚本**——修改电机参数、控制参数、温度系数等都在这里改 |
| `IPMSMTorqueDQTrain.slx` | **训练模型**——用于生成训练数据集，内部包含 IPMSM 仿真和控制回路 |
| `IPMSMTorqueDQTest.slx` | **测试模型**——用于生成测试数据集，验证模型效果 |
| `DatasetMake.m` | **数据集自动生成脚本**——自动批量仿真，遍历不同转速/转矩工况，输出标准化 CSV 数据集 |
| `pkl/` | **预训练模型目录**——存放训练好的 `.pkl` 模型文件，可直接加载测试，但效果不一定好 |

## 快速使用

### 1. 修改参数

打开 `IPMSMTorqueDQData.m`，根据需要修改电机参数：

- 电机参数：`Ld`, `Lq`, `Rs`, `psim` 等
- 控制参数：`Kp_id`, `Ki_id`, `Kp_iq`, `Ki_iq`
- 温度系数：`alpha`（电阻温度系数）、`alpha_flux`（磁链温度系数）
- 热参数：`stator_thermal_mass`、`rotor_thermal_mass` 等

### 2. 生成训练数据集

在 MATLAB 中运行：

```matlab
DatasetMake
```

脚本会：
1. 自动加载 `IPMSMTorqueDQData.m` 中的参数
2. 打开 `IPMSMTorqueDQTrain.slx` 模型
3. 按网格稳态 + 随机切换两种工况批量仿真
4. 输出 `ipmsm_torque_dq_dataset.csv` 数据集

### 3. 测试

打开 `IPMSMTorqueDQTest.slx`，手动运行 Simulink 仿真进行测试验证。

### 4. 使用预训练模型

`pkl/` 目录下存放了训练好的模型（如 `ols_model_20f.pkl`），可直接加载用于测试，但模型效果未经充分验证，结果不一定理想。

## 依赖

- MATLAB / Simulink
- Simscape Electrical

## 数据集格式

CSV 文件包含以下列：

```
i_d, i_q, u_q, u_d, motor_speed, torque, ambient, Tstator, Trotor, profile_id
```

| 列名 | 含义 |
|------|------|
| `i_d`, `i_q` | d/q 轴电流 |
| `u_d`, `u_q` | d/q 轴电压 |
| `motor_speed` | 电机转速 (rpm) |
| `torque` | 转矩 (N·m) |
| `ambient` | 环境温度 |
| `Tstator` | 定子温度 |
| `Trotor` | 转子温度 |
| `profile_id` | 工况编号 |

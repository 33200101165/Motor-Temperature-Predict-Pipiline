# PMSM Drive Thermal Example

基于 Simulink 的永磁同步电机（PMSM）热模型仿真与数据集生成项目。

## 文件说明

| 文件 | 用途 |
|------|------|
| **PMSMDriveThermalTrain.slx** | Simulink 训练模型，用于生成训练数据集 |
| **PMSMDriveThermalTest.slx** | Simulink 测试模型，用于测试/验证模型效果 |
| **PMSMDriveThermalData.m** | 电机参数脚本（电感、电阻、极对数、转速等），运行仿真前需预加载 |
| **DatasetMake.m** | 批量自动化脚本——遍历不同转速，运行 Train 模型并输出标准化 CSV 数据集 |
| `pmsm_thermal_train_dataset.csv` | DatasetMake.m 生成的训练数据集 |
| **pkl/** | 训练好的模型文件（.pkl），可用于测试，效果不一定好 |
| `simlogNeedsUpdate.m` | Simulink 日志更新辅助脚本 |

## 快速开始

1. 打开 MATLAB，切换到当前目录
2. 修改电机参数（如需）：编辑 `PMSMDriveThermalData.m`
3. 生成训练数据：运行 `DatasetMake.m`
4. 生成的 CSV 保存在当前目录下，可用于训练你自己的模型
5. `pkl/` 下的 `.pkl` 文件可直接加载用于推理测试

## pkl 目录下的模型

```
pkl/
├── pmsm_baseline_model.pkl       # 基线模型
├── pmsm_optimized_lgbm_model.pkl # LightGBM 优化模型
├── pmsm_narx_model.pkl           # NARX 模型
├── pmsm_narx_mlp_model.pkl       # NARX + MLP 混合模型
├── pmsm_ewma_model.pkl           # EWMA 模型
└── pmsm_ewma_mlp_model.pkl       # EWMA + MLP 混合模型
```

> ⚠️ 以上模型为实验性产物，效果不一定好，仅供参考和测试。

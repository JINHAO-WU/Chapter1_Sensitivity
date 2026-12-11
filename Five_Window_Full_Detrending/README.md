# Five-Window Full Detrending (Input + Target Detrending)

本目录用于后续全去趋势敏感性实验（**先去季节循环、再去除全时段线性趋势、再按历月标准化输入 SST/OHC 格点场，配合去趋势 Niño 3.4 目标**），以检验输入场预处理顺序对 HamCNN 预报表现的影响。原内部实验代号为 `DT02`，现已统一更名为 `Five_Window_Full_Detrending` 并移除全部 Google Colab 打包与 notebook 代码，改为纯 **JASMIN / CUDA** 工作流。

> **当前阶段说明（下一阶段里程碑）**：
> - 早期在 Colab 上完成的 2 组近期窗试点产物（原 `Tuned/`，内嵌 `"experiment": "DT02"` 元数据）已完整归档至本地 `archive/exploratory/dt02_colab_pilot_tuned/` 保留原元数据；
> - 本目录当前保留并完成了全部 6 个脚本对根目录 [`shared_core/`](../shared_core/) 与 `Data/Detrended/` 的统一对接（目前针对 NOAA / HadISST SST-only 近期窗验证流程）；
> - **完整的 58 组 JASMIN 全去趋势流水线（扩展至 OHC300、CMIP6、迁移学习与全部 5 个 30 年窗口）将在下一阶段实施**：届时先以单个 case 全链路跑通（数据准备 → Optuna 断点续跑 → refit → 预测读取 → 绘图），验证无误后再批量提交 JASMIN `orchid` 数组作业。完成后只需在 `Five_Window_Specific_Tuning_Plot_Scripts/A_basic_sources.py` 将 `ACTIVE_EXPERIMENT` 切换为 `"full_detrending"` 即可一键刷新全套论文图表。

## 脚本说明（全部调用 `shared_core/`）

| 脚本 | 作用 |
| --- | --- |
| `experiment_config.py` | 集中配置原始 SST、共享 `Data/Obs/SST` 与 `Data/Detrended/Obs` 路径、窗口与实验名 `Full_Detrending` |
| `prepare_sst.py` | 用 CDO 双线性插值到统一网格，保留有效格点掩膜，执行「去季节循环 → OLS 去线性趋势 → 残差历月 z-score（`ddof=0`）」 |
| `train_sst_only.py` | 固定超参数 CUDA 重训入口，保存预测 pickle、权重与哈希清单 |
| `run_tuned_experiment.py` | 纯 CUDA / JASMIN Optuna TPE 搜索（1,000 trials，前 100 次随机探索）与自动 refit 入口 |
| `compare_with_dt01.py` | 在相同去趋势 Niño 3.4 标签下逐提前期对比全去趋势与目标去趋势（DT01）预报指标 |
| `plot_i2_dt02_vs_dt01.py` | 按 I₂ 版式绘制全去趋势 vs. 目标去趋势时间序列、相关系数与标准差对照图 |

## 运行方式（PyTorch + CUDA 环境）

```powershell
python Five_Window_Full_Detrending/prepare_sst.py
python Five_Window_Full_Detrending/run_tuned_experiment.py
python Five_Window_Full_Detrending/compare_with_dt01.py
python Five_Window_Full_Detrending/plot_i2_dt02_vs_dt01.py
```

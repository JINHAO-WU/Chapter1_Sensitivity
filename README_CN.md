# Chapter 1：深度学习 ENSO 预报的时间与训练敏感性分析

*语言：[English](README.md) | **中文***

本项目用于评估历史评估窗口选择与训练数据配置如何影响卷积神经网络（HamCNN）对提前期 1–18 个月 Niño 3.4 指数的预报表现。

当前论文主流程基于**去趋势 Niño 3.4 目标**（`Five_Window_Nino34_Target_Detrending`），覆盖五个 30 年历史窗口（`1876–1905`、`1906–1935`、`1935–1964`、`1966–1995`、`1996–2025`）与十种训练配置（共 50 组逐窗 Optuna TPE 调参与 seed-0 重训结果）。

---

## 目录结构

```text
Chapter1_Sensitivity/
├─ shared_core/                              共用模型、数据读取、Optuna 搜索与实验注册表
│  ├─ experiment_registry.py                 10 种标准实验配置、CMIP6 列表与路径/窗口构建器
│  ├─ Readme_CMIP6.txt                       10/20 模型 CMIP6 成员清单
│  ├─ models.py                              HamCNN 架构（3 层 Conv+Tanh，2 层 MaxPool，2 层无激活 Linear）
│  ├─ data_utils.py                          滑窗 PyTorch Dataset 与随机种子工具
│  ├─ read_data.py                           NetCDF SST/OHC/Niño 3.4 读取器
│  ├─ training.py                            FP32 训练/重训与迁移学习（支持 same_as_finetuning）
│  ├─ optuna_tpe_search.py                   支持断点续跑（SQLite + 采样器状态）的 Optuna TPE 搜索
│  └─ pipeline_utils.py                      原子写盘、文件锁与 SHA-256 校验工具
├─ Sensitivity_CNN_scripts/                  本机 / VS Code 模型训练与评估入口（调用 shared_core）
│  ├─ A_Parameter_set.py                     顶部配置块（实验、数据模式、窗口、自动/手动超参）
│  └─ A_Main_Run.py                          直接运行训练与评估（自动识别 CUDA / CPU）
├─ Parameter_Research_Optuna/                本机 / VS Code Optuna 超参数搜索入口（调用 shared_core）
│  └─ optuna_tpe_search.py                   顶部配置块 + 可断点续跑 TPE 搜索入口
├─ Five_Window_Nino34_Target_Detrending/     当前论文主实验（去趋势目标校验、制表与 JASMIN 同步）
│  ├─ combined_config.py                     路径、五窗定义与历史 provenance 路径解析
│  ├─ verify_batch.py                        独立校验 50/50 组 Optuna 与 seed-0 预测（无需旧基线）
│  ├─ compare_archive.py                     汇总指标及（本地有旧基线时）与原版未去趋势结果的配对比较
│  ├─ plot_paired_lines.py                   去趋势 vs. 原版基线配对折线图
│  ├─ sync_jasmin.py                         从 JASMIN 同步新增完成批次
│  └─ tables/                                轻量汇总表与论文补充表（paper_tables/）
├─ Five_Window_Full_Detrending/              后续 JASMIN 全去趋势实验（输入 SST/OHC + 目标均去趋势）
│  ├─ experiment_config.py                   全去趋势输入预处理与搜索路径配置
│  ├─ prepare_sst.py                         重网格、去季节循环、OLS 去线性趋势、按历月 z-score
│  ├─ train_sst_only.py                      固定超参 CUDA 重训入口
│  ├─ run_tuned_experiment.py                纯 CUDA / JASMIN Optuna 搜索 + 重训入口
│  ├─ compare_with_dt01.py                   与目标去趋势版（DT01）逐提前期对比
│  └─ plot_i2_dt02_vs_dt01.py                时间序列与逐提前期技能/振幅对比图
├─ Five_Window_Specific_Tuning_Plot_Scripts/ 论文正文与补充图表绘图及导表脚本
│  ├─ A_basic_sources.py                     顶部单行开关 ACTIVE_EXPERIMENT 统一数据源
│  ├─ plot_all.py                            一键批量绘制全部可用论文图件
│  ├─ export_paper_tables.py                 一键导出补充表 Table S2 / S3 / S4
│  ├─ lib/                                   5 个底层公共工具库（样式、输出、坐标、ENSO 分类、协方差贡献）
│  └─ plots/                                 16 个独立出图脚本（A–K，含 Fig. 1 架构图）
├─ Data/                                     （仅本地，gitignored）Obs/、CMIP6/、NMME/、共用 Detrended/ 标签
├─ shared_assets/A_CNN_architecture/         （仅本地，gitignored）可编辑 Fig. 1 PPTX/PDF/PNG 资产
├─ Presentations/                            （仅本地，gitignored）组会/研讨会 PPT、配图与讲稿
├─ archive/                                  （仅本地，gitignored）原未去趋势五窗结果、旧共享参数脚本与私密笔记
└─ requirements.txt                          Python 依赖清单
```

---

## 常用本地运行命令（PyTorch 环境）

```powershell
# 1. 批量绘制论文全部可用图件 + 导出补充表 + 重绘 Fig. 1
python Five_Window_Specific_Tuning_Plot_Scripts/plot_all.py
python Five_Window_Specific_Tuning_Plot_Scripts/export_paper_tables.py
python Five_Window_Specific_Tuning_Plot_Scripts/plots/A_plot_cnn_architecture.py

# 2. 校验 50/50 组去趋势归档与配对基线对照
python Five_Window_Nino34_Target_Detrending/verify_batch.py
python Five_Window_Nino34_Target_Detrending/compare_archive.py

# 3. 本机 / VS Code 单独运行 Optuna 搜索或模型训练
python Parameter_Research_Optuna/optuna_tpe_search.py
python Sensitivity_CNN_scripts/A_Main_Run.py
```

在 `Five_Window_Specific_Tuning_Plot_Scripts/A_basic_sources.py` 顶部修改一行即可切换全套出图数据源：
```python
ACTIVE_EXPERIMENT = "target_detrending"  # "target_detrending" | "full_detrending" | "original"
```

---

## HPC / JASMIN 提交与论文口径说明

- **运行方式**：本地或 VS Code Remote-SSH 单次运行直接执行对应 Python 入口；多窗/多配置大批量搜索在 JASMIN `orchid`（NVIDIA A100，24h 上限）通过 Slurm 数组作业（`sbatch` + `$SLURM_ARRAY_TASK_ID`）提交。`shared_core/optuna_tpe_search.py` 每完成一个 trial 自动保存 SQLite 数据库与 TPE 采样器状态，支持满 22h 软上限后自动 requeue 续跑。
- **论文口径**：正文与 Code/Data Availability 仅写清计算平台（JASMIN `orchid` A100、Slurm 数组、FP32、seed 0 与 GitHub 仓库），不提及具体文件传输工具。

---

## 论文图表 ↔ 脚本速查表

| 论文编号 | 脚本（默认在 `Five_Window_Specific_Tuning_Plot_Scripts/plots/` 下） | 内容 |
| --- | --- | --- |
| **Fig. 1** | `A_plot_cnn_architecture.py` | HamCNN 架构示意图（输出至 `shared_assets/A_CNN_architecture/`） |
| **Fig. 2** | `B_plot_lead_correlation.py` | 1996–2025 10 种配置 lead 1–18 Pearson 相关 |
| **Fig. 3** | `C_plot_month_lead_correlation.py` | 首预报月 × lead 相关热图（NOAA 基准 + 其余差值） |
| **Fig. 4** | `D_plot_enso_phase_mean_bias.py` | 暖/冷观测月份逐 lead 条件平均偏差 |
| **Fig. 5** | `I_2_plot_nino34_variant_time_series.py` | 固定 lead（6/12）逐月 Niño 3.4 预报序列 |
| **Fig. 6** | `I_3_plot_target_month_correlation_and_std.py` | 按目标历月比较相关系数与标准差（lead 12） |
| **Fig. 7** | `G_plot_annual_contribution_heatmap.py` | 五窗月度观测 + 年度协方差贡献热图（lead 6） |
| **Fig. 8** | `H_plot_enso_classification_metrics.py` | 五分类混淆矩阵与精确率/召回率/F1（lead 6） |
| **Fig. 9** | `F_plot_window_comparison.py` | 四窗（1876–1995）与五窗总览相关曲线 |
| **Fig. 10** | `E_plot_nino34_std_seasonality.py` | 季节预报标准差随提前期变化（`ddof=1`） |
| **Fig. S1 / Table S1** | `J_plot_ohc_data_consistency.py` | SODA 与 ORAS5 OHC300 拼接一致性（统计量用 `ddof=0`） |
| **Fig. S2** | `A_1_plot_nino34_window_selection.py` | 126 个 30 年滑窗去趋势 NOAA SD 及五个选定窗口 |
| **Fig. S3** | `K_plot_enso_category_support.py` | 五窗 360 月 NOAA 类别月数（对称闭区间 ±0.5/±1.5 °C） |
| **Fig. S4** | `A_2_plot_NOAA_HadISST_nino34.py` | 五窗 NOAA 与 HadISST 去趋势观测指数对照 |
| **Fig. S5–S20** | `B`、`C`、`C_plot_three_month_target_season_correlation.py`、`D`、`E`、`G`、`H`、`I_2`、`I_3` | 多窗历史诊断、3 个月目标季节热图与年度差值热图 |
| **Fig. S21** | `I_1_plot_NOAA_HadISST_20CMIP6_skill_gain.py` | 9 组 NOAA vs. HadISST 对比（待 JASMIN 8 组 HadISST 补齐） |
| **Tables S2–S4** | `../export_paper_tables.py` | 50 组选定超参、lead 6/12/18 相关（全精度+3位小数）、lead 6 观测类别月数 |
| **Table S5** | `../export_paper_tables.py`（待 8 组 HadISST 到齐） | 9 组 NOAA vs. HadISST 汇总表（1996–2025） |

---

## 关键方法备忘

- **模型结构**：`shared_core/models.py` 的 `HamCNN` 两层全连接之间**无 Tanh 激活**（`Flatten → Linear → Linear`）。
- **迁移学习**：`shared_core/training.py` 支持 `pretrain_epoch_rule="same_as_finetuning"`（预训练轮数与采样 `max_epochs` 一致，微调前重置 optimizer 与 history）。
- **样本数**：默认 6 个月输入 + 18 个月预报对应每窗 **336** 个样本；12 个月输入对应 **330** 个样本。
- **去趋势 NOAA 五窗标准差（360 月，`ddof=1`）**：`1876–1905` `0.9788 °C`、`1906–1935` `0.8259 °C`、`1935–1964` `0.7824 °C`、`1966–1995` `0.8621 °C`、`1996–2025` `0.8996 °C`。

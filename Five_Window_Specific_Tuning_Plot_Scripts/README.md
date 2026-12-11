# 五窗分别调参方案：绘图与制表说明

本目录包含论文全部正文与补充图表的绘图与导出脚本，默认读取 [Five_Window_Nino34_Target_Detrending](../Five_Window_Nino34_Target_Detrending/README.md) 的去趋势 Niño 3.4 归档结果（50 份正式预测：10 种配置 × 5 个 30 年窗口）。各窗参与本窗超参数选择，属回顾性评估。历史原始尺度结果与图件已归档至本地 `archive/original_targets_five_window/`。

## 1．顶部配置切换（`A_basic_sources.py`）

修改 `A_basic_sources.py` 顶部的单行开关即可切换整套绘图脚本的数据源（同时保留 `USE_DETRENDED_TARGETS` 派生常量向后兼容）：

```python
ACTIVE_EXPERIMENT = "target_detrending"  # "target_detrending" | "full_detrending" | "original"
```

- `"target_detrending"`（默认）：读取 `Five_Window_Nino34_Target_Detrending/Predictions/` 与根目录 `Data/Detrended/Obs/`，输出至 `Five_Window_Nino34_Target_Detrending/figures/five_window_tuning/` 与 `tables/five_window_tuning/`。
- `"full_detrending"`：预留给未来完成全去趋势 58 组 JASMIN 搜索后的 `Five_Window_Full_Detrending/Tuned/`。
- `"original"`：指向本地归档 `archive/original_targets_five_window/` 与 `Data/Obs/ENSO/`。

当前五窗：`1876–1905`、`1906–1935`、`1935–1964`、`1966–1995`、`1996–2025`；默认 6 个月输入（每窗 336 样本 × 18 个提前期）。

## 2．脚本索引与运行方式

在项目 PyTorch 环境下，从项目根目录或本目录均可直接运行：

```powershell
# 批量重绘全部可用五窗图件
python Five_Window_Specific_Tuning_Plot_Scripts/plot_all.py

# 一键导出补充表 Table S2 / S3 / S4（写入 tables/paper_tables/）
python Five_Window_Specific_Tuning_Plot_Scripts/export_paper_tables.py

# 单独重绘 Fig. 1 CNN 架构图（写入 shared_assets/A_CNN_architecture/）
python Five_Window_Specific_Tuning_Plot_Scripts/A_plot_cnn_architecture.py
```

| 脚本 | 产出内容 | 对应论文位置 |
| --- | --- | --- |
| `A_plot_cnn_architecture.py` | HamCNN 架构图（可编辑 PPTX / PDF / 预览 PNG） | Fig. 1 |
| `A_1_plot_nino34_window_selection.py` | 126 个 30 年滑窗去趋势 NOAA SD 及五个选定窗口 | Fig. S2 |
| `A_2_plot_NOAA_HadISST_nino34.py` | 五窗 NOAA 与 HadISST 去趋势观测指数对照 | Fig. S4 |
| `B_plot_lead_correlation.py` | 五窗 10 种配置 lead 1–18 Pearson r | Fig. 2 & SI |
| `C_plot_month_lead_correlation.py` | 首预报月 × lead 相关热图（NOAA 绝对值 + 其余差值） | Fig. 3 & SI |
| `C_plot_three_month_target_season_correlation.py` | 三月滑动目标季节 × lead 相关热图 | SI |
| `D_plot_enso_phase_mean_bias.py` | 暖/冷观测月份条件平均偏差（预测减观测） | Fig. 4 & SI |
| `E_plot_nino34_std_seasonality.py` | 季节标准差随 lead 变化（`ddof=1`） | Fig. 10 & SI |
| `F_plot_window_comparison.py` | 五窗总览与四窗（1876–1995）对比 | Fig. 9 & SI |
| `G_plot_annual_contribution_heatmap.py` | 五窗月度观测 + 年度协方差贡献及差值热图 | Fig. 7 & SI |
| `H_plot_enso_classification_metrics.py` | Lead 6 五分类混淆矩阵、精确率/召回率/F1 | Fig. 8 & SI |
| `I_1_plot_NOAA_HadISST_20CMIP6_skill_gain.py` | 9 组 NOAA vs. HadISST 配对相关（待 8 组 HadISST 到齐后启用） | Fig. S21 |
| `I_2_plot_nino34_variant_time_series.py` | 固定 lead（6/12）逐月序列与技能/变率对比 | Fig. 5 & SI |
| `I_3_plot_target_month_correlation_and_std.py` | 按目标历月比较相关系数与标准差（lead 12） | Fig. 6 & SI |
| `J_plot_ohc_data_consistency.py` | SODA 与 ORAS5 OHC300 拼接一致性诊断（`ddof=0`） | Fig. S1 / Table S1 |
| `K_plot_enso_category_support.py` | 五窗完整 360 月 NOAA 类别月数（复用 `enso_categories.classify_nino` 对称闭区间 ±0.5/±1.5 °C） | Fig. S3 |
| `export_paper_tables.py` | 导出 `Table_S2`、`Table_S3`（全精度 + 3 位小数）、`Table_S4`（lead 6 月数） | Tables S2–S4 |

## 3．关键口径提醒

- **分类阈值统一**：`enso_categories.classify_nino` 与 `K_plot_enso_category_support.py` 均采用对称闭区间阈值：`Strong EN ≥ +1.5 °C`、`Weak EN [+0.5, +1.5) °C`、`Neutral (−0.5, +0.5) °C`、`Weak LN (−1.5, −0.5] °C`、`Strong LN ≤ −1.5 °C`。
- **导出控制**：在 `analysis_output.py` 顶部可调整 `EXPORT_TABLES`、`OVERWRITE_OUTPUTS`、`OUTPUT_FORMATS`。
- **历史诊断脚本归档**：一次性探索脚本 `A_1_plot_DT01_window_selection.py` 与 `I_4_run_NOAA_HadISST_input_swap.py` 已迁入本地 `archive/exploratory/`。

# Five-Window Niño 3.4 Target Detrending

本目录统一管理去趋势目标（`DT01`、`DT01_Extended`、`DT01_20CMIP6`）的 10 种配置 × 5 个 30 年窗口（共 50 组已完成并通过校验的 Optuna TPE 搜索与 seed-0 重训结果），并作为论文正文与补充图表的主数据源。

## 当前覆盖与核心摘要

- **正式归档进度**：50/50 组（每组 1,000 次完整 trial + seed-0 权重与预测）已全部通过校验；8 组 `1996–2025` 补充 HadISST 配置正在 JASMIN `orchid` 集群运行，完成后接入。
- **共用代码与数据位置**：
  - 共用训练/搜索/校验模块已抽离至根目录 [`shared_core/`](../shared_core/)；
  - 40 份去趋势 Niño 3.4 标签已合并至根目录 `Data/Detrended/`（通过 `combined_config.py` 路径解析自动路由，完整保留 `status/provenance.json` 原始键与 SHA-256 哈希）；
  - 历史原始目标五窗基线已迁入本地 `archive/original_targets_five_window/`。

## 常用脚本（项目根目录或本目录均可直接运行）

```powershell
# 1. 独立校验 50/50 去趋势 Optuna 与预测产物（无需本地 archive 基线）
python Five_Window_Nino34_Target_Detrending/verify_batch.py

# 2. 汇总指标并（在本地 archive 基线存在时）生成与原始目标的配对对照表
python Five_Window_Nino34_Target_Detrending/compare_archive.py

# 3. 绘制同配置去趋势 vs. 原始目标配对折线图
python Five_Window_Nino34_Target_Detrending/plot_paired_lines.py

# 4. 从 JASMIN 同步新增完成批次
python Five_Window_Nino34_Target_Detrending/sync_jasmin.py
```

## 表格文件（轻量化追踪，其余大文件由 `.gitignore` 屏蔽）

| 路径 | 内容 |
| --- | --- |
| `tables/task_coverage.csv` | 50 项任务的 Slurm 状态、完成 trial 数、最优参数与校验状态 |
| `tables/lead_metrics.csv` | 逐配置、窗口、提前期的去趋势指标、原版基线指标与变化量 |
| `tables/lead_counts_r_gt_0p5.csv` | 逐配置与窗口统计 `Pearson r > 0.5` 的提前期个数 |
| `tables/DT01_product_gaps.csv` | NOAA 与 HadISST 逐窗口/提前期技巧差值对比 |
| `tables/paper_tables/` | 由 `export_paper_tables.py` 导出的论文补充表（`Table_S2`、`Table_S3`、`Table_S4`） |
| `Optuna/`、`Predictions/`、`figures/`、`tables/paired_monthly.csv` | 本地大产物，已由根 `.gitignore` 排除出 GitHub |

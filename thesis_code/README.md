# 面向光伏电站巡检的多无人机协同路径优化研究 — 实验代码

> ⚠️ **核心算法实现（`algorithm/`）和参数配置（`config.py`）在论文发表前暂不公开。**
> 项目结构、数据加载器、可视化代码和实验脚本均完整可用。

## 项目结构

```
thesis_code/
├── pyproject.toml               ⭐ 项目元数据（pip install -e .）
├── requirements.txt              Python依赖声明
├── config.py                    🔒 统一参数配置（暂不公开，详见根目录README）
├── README.md                    本文件
│
├── scripts/                     CLI 实验脚本
│   ├── run_experiment.py        ⭐ 统一实验框架（所有实验入口）
│   ├── run_ilp_n20.py           ILP精确求解（Gurobi，独立脚本）
│   ├── run_moead_comparison.py  MOEA/D对比实验入口
│   ├── run_taguchi.py           田口实验入口
│   ├── run_wilcoxon.py          Wilcoxon秩和检验
│   ├── regenerate_all.py        ⭐ 一键生成论文全部图片
│   └── verify_paths.py          图片路径校验
│
├── algorithm/                   🔒 算法实现（暂不公开）
│   ├── mo_aco_alns.py           ⭐ 主算法 ACO-ALNS
│   └── ...                      其他7+算法实现
│
├── utils/                       工具模块（基础设施层）
│   ├── problem.py               LRPProblem / LRPSolution / 核心数据结构
│   ├── prodhon_loader.py        Prodhon CLRP基准数据加载
│   ├── barreto_loader.py        Barreto多源数据集加载
│   ├── real_data_loader.py      常州光伏数据加载
│   ├── experiment_utils.py      结果序列化 + HV计算 + Pareto合并
│   ├── result_visualizer.py     可视化核心（FONT_SIZES, ALGO_COLORS 等常量）
│   └── logging_config.py        日志配置
│
├── visualization/               图表生成层（论文全部图片）
│   ├── gen_pareto_comparison_figures.py   图5.4/5.5 Pareto前沿对比
│   ├── gen_convergence_figures.py        图5.6/5.7 收敛曲线
│   ├── gen_ilp_comparison.py             图5.3 ILP精确求解对比
│   ├── regen_ablation.py                 图5.8 消融实验Pareto对比
│   ├── visualize_k_sensitivity.py        图5.9/5.10/5.11 K值敏感性分析
│   ├── gen_changzhou_route_inset.py      常州案例路线图
│   ├── gen_moead_comparison_figures.py   MOEA/D vs ACO-ALNS对比图
│   └── gen_tables.py                     LaTeX表格数据生成
│
├── results/                     实验结果（已加入.gitignore）
│   ├── main_experiment/         主实验（对比算法）
│   ├── ablation/                消融实验结果（V1/V2/V3/V4）
│   ├── k_sensitivity/           K敏感性实验结果（K=4~10）
│   ├── case_study/              常州案例研究结果
│   ├── ilp/                     ILP精确解结果
│   ├── taguchi/                 田口实验数据
│   └── archive/                 已完成的历史实验归档
│
└── ../thesis_figures/           论文正式图表（与thesis_code同级）
    ├── ilp_comparison/          图5.3
    ├── pareto_comparison/       图5.4/5.5
    ├── convergence/             图5.6/5.7
    ├── ablation/                图5.8
    ├── k_sensitivity/           图5.9/5.10/5.11
    ├── data_distribution/       图5.1/5.2
    └── case_study/              图5.12+/5.13+
```

> **注意**: `results/` 和 `thesis_figures/` 已加入 `.gitignore`，不纳入版本控制。

## 环境安装

> ⚠️ 由于核心算法代码暂不公开，直接 `pip install -e .` 会失败。可视化脚本和实验数据分析功能正常工作。

```bash
cd thesis_code
pip install -r requirements.txt
```

## 实验设计

| 实验 | 数据集 | Seeds | 时限 |
|------|--------|-------|------|
| 正式对比 | Prodhon n20/n50/n100 + Barreto 4实例 | 5 | 60/60/120s |
| 消融(2×2) | Prodhon n20/n50/n100 | 5 | 60/60/120s |
| K敏感性 | Prodhon n100 | 5 | 120s |
| 常州案例 | 常州 n40/80/100 | 1 | 120s |
| ILP精确解 | Prodhon n20 | 1 | 3600s |

## 算法命名规范

所有 JSON 数据文件和可视化代码中，主算法统一使用 **`ACO-ALNS`** 作为标识名（不再使用 `MO-ACO-ALNS`）。

| 代码标识 | 论文中的名称 |
|----------|------------|
| `ACO-ALNS` | ACO-ALNS |
| `NSGA-II` | NSGA-II |
| `Improved-NSGA-II` | 改进NSGA-II |
| `MOEA/D` | MOEA/D |
| `SPEA2` | SPEA2 |
| `MOPSO` | MOPSO |
| `MO-ACO` | 去除ALNS(MO-ACO)（仅消融实验） |

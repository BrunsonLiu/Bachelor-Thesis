# 面向光伏电站巡检的多无人机协同路径优化研究

> 武汉大学本科生毕业论文（设计）
> 专业：管理科学与工程 | 完成时间：2026年

> ⚠️ **注意**：核心算法实现（`algorithm/`）和参数配置（`config.py`）在论文正式发表前暂不公开，详见下方 [算法代码说明](#算法代码说明)。项目结构、数据加载器、可视化代码和实验脚本均完整可用。

---

## 研究概述

**问题**：将光伏电站多无人机巡检任务建模为**双目标选址-路径问题 (bi-objective LRP)**，同时优化：

| 目标 | 符号 | 含义 | 单位 |
|------|------|------|------|
| f1 | total_distance | 所有无人机所有 trip 的飞行距离之和 | 米 (m) |
| f2 | C_max | 所有机场的最大完成时间（makespan） | 分钟 (min) |

> K（机场数量）为外生参数，不作为优化目标。优化结果为 Pareto 前沿。

---

## 算法体系（8+ 算法）

### 主算法与消融

| 算法 | 类名 | 定位 |
|------|------|------|
| **MO-ACO-ALNS** | `MOACOAlgorithmWithALNS` | 主算法（ACO + ALNS增强） |
| MO-ACO | `MOACOAlgorithm` | 消融对照（纯ACO，无ALNS） |

### 对比基准

| 算法 | 类名 | 类型 |
|------|------|------|
| NSGA-II | `GeneticAlgorithm` | 基于支配 |
| Improved NSGA-II | `ImprovedNSGA2` | 基于支配（参考文献对标） |
| MOEA/D | `MOEAD` | 基于分解（Tchebycheff） |
| MOPSO | `MOPSO` | 群体智能（粒子群） |
| SPEA2 | `SPEA2` | Pareto+外部档案 |
| ILP (Gurobi) | `ILPExactSolver` | 精确求解（小规模） |

### 消融变体

| 算法 | 消融内容 |
|------|----------|
| 消融-D3 | ALNS destroy 算子从 3 个减为 1 个 |
| 消融-D10 | ALNS destroy 算子从 3 个增为 10 个 |
| 消融-单信息素 | 三层信息素退化为单层路径信息素 |

> 所有算法统一入口方法为 `solve()`，返回 `List[LRPSolution]`（Pareto 档案）。

---

## 核心创新点

### 1. 三层信息素架构（9 个信息素矩阵）

| 层级 | 索引 | 矩阵数 | 作用 | 更新策略 |
|------|------|--------|------|---------|
| **τ_airport** | [c] | 1 | 引导机场选择（从 m 个候选中选 K 个） | 按权重分区更新 |
| **τ_assignment** | [j][k] | 2 (dist/cmax) | 引导任务分配（任务 j → 机场 k） | 按权重分区更新 |
| **τ_route** | [i][j] | 6 (dist/cmax × start/end) | 引导路径构造（边选择） | 每代精英更新 |

- Phase 0 每只蚂蚁基于 τ_airport × η_airport 动态选择 K 个机场
- 自适应 ε-greedy：ε(t) = 0.10 - 0.07 × (t/T)²，前期探索、后期收敛
- 路径层 τ_start / τ_end 分别覆盖机场→首任务、末任务→机场的边
- `_compose_route_tau` 统一组合路径层信息素，回场边用 RETURN_EDGE_WEIGHT=0.2 软引导

### 2. MO-ACO 主框架

- **自适应挥发率**：ρ(t) = 0.30 - 0.22 × (t/T)²，范围 0.08~0.30
- **加权乘积启发式**：η = η_dist^(1-λ) × η_cmax^λ，λ 从 0→1 均匀扫描（n_λ=7 方向）
- **替换策略**：精英档案拥挤区域替换（HVPL-S2）
- **档案管理**：主档案 200（拥挤度裁剪）+ 精英档案 50
- **精炼阶段**：最后 20% 时间对精英解深度搜索
- **信息素重启**：连续 80 代无 HV 改进则信息素衰减至 30%-50%
- **HV 参考点**：全局固定 (452000.0, 630.0)，初始化时一次性确定，保证 HV 单调可比

### 3. 轻量 ALNS 嵌入

| 组件 | 算子 | 说明 |
|------|------|------|
| **Destroy** | bottleneck / worst / reassign | 移除瓶颈或高成本任务 |
| **Repair** | cmax_aware / greedy / cross_airport | C_max 导向 / 距离导向 / 跨机场重分配 |
| **Post-processing** | trip_merge / or_opt / swap | trip 合并 / 序列重排 / 任务交换 |
| **Cross-trip** | cross_trip_relocate | 跨 trip 任务迁移（精炼阶段） |

- **自适应算子选择**：Ropke & Pisinger (2006) 滑动窗口（size=50）+ 反应系数 0.1 + 轮盘赌
- **差解接受**：固定 10% 概率接受差解（不使用 SA 温度衰减）
- **触发概率**：p_alns = 0.15，移除比例 r_remove = 0.20

---

## 关键参数（config.py，正式采用 A 组）

| 参数 | 值 | 说明 |
|------|-----|------|
| 无人机续航 | 60 min | 单次起飞最大飞行+巡检时间 |
| 换电时间 | 5 min | 两次起飞之间的固定间隔 |
| 飞行速度 | 15 m/s (54 km/h) | 巡航速度 |
| 时间窗口 | 540 min (9h) | 全部巡检完成的最晚时间 |
| ACO α / β | 1.0 / **5.0** | 信息素权重 / 启发式权重（β 为田口最显著因素） |
| ACO ρ | 自适应 0.08~0.30 | 挥发率 ρ(t) = 0.30 - 0.22×(t/T)² |
| ACO τ₀ / ξ | 0.10 / 0.1 | 初始信息素 / 信息素下界 |
| ACO Q | 100 | 信息素增量常数 |
| 蚂蚁数 | 30 | 每代蚂蚁数量 |
| n_λ | 7 | 加权乘积启发式扫描方向数 |
| ALNS 触发概率 | 0.15 | 每只蚂蚁触发 ALNS 的概率 |
| ALNS 移除比例 | 0.20 | destroy 算子移除比例 |
| ALNS 滑动窗口 | 50 | 自适应算子选择窗口大小 |
| ALNS 反应系数 | 0.1 | 自适应算子选择反应系数 |
| 差解接受 | 固定 10% 概率 | 变差时以固定概率接受（避免过早收敛） |
| ε-greedy | 0.10 → 0.03 | 自适应机场探索概率 ε(t) = 0.10 - 0.07×(t/T)² |
| 巡检时间 | t = 5 + Area/500 min | 基础时间 + 面积/500 |
| 终止条件 | n≤50: 60s, n=100: 120s | 时间限制（精炼=剩余时间 20%） |

---

## 实验设计

### 数据集（共 26 实例）

| 数据源 | 任务数 n | K | 实例数 | 时间限制 | 说明 |
|--------|---------|---|--------|---------|------|
| Prodhon CLRP | 20 | 2 | 4 | 60s | 标准 LRP 基准 |
| Prodhon CLRP | 50 | 3 | 8 | 60s | 中等规模 |
| Prodhon CLRP | 100 | 6 | 6 | 120s | 较大规模 |
| Barreto LRP | 31~103 | — | 4 | 60s | Christ75, Or117, Das88, Gaspelle6 |
| 常州 Case Study | 40/80/100 | 4/6/6 | 3 | 60/120s | 真实光伏数据，仅跑 MO-ACO-ALNS |

- **Prodhon**：标准 CLRP benchmark，坐标缩放 x100 至米级
- **Barreto**：经典 LRP benchmark，多尺度实例验证
- **常州**：CPVPD-2024 数据库，经纬度转平面坐标，候选机场由多尺度 K-means 生成 + ±100m 扰动

### 正式实验配置

- **主实验 Seeds**：5 个（17, 53, 89, 204, 371）
- **n=20/50**：6 算法（MO-ACO-ALNS, Improved-NSGA-II, NSGA-II, SPEA2, MOPSO, MOEA/D）
- **n=100**：7 算法（额外含 MO-ACO 纯算法）
- **ILP**：仅 n=20，独立脚本 `run_ilp_n20.py`
- **田口参数调优**：ABCD 四组参数 × 3 seed
- **消融实验**：D3/D10/单信息素 × 3 seed
- **K 敏感性分析**：K 变化实验 × 3 seed
- **增量保存**：每完成一个 (algorithm, seed, instance) 自动保存 checkpoint，支持断点续跑

### 实验板块

| 板块 | 内容 | 算法 | Seeds | 状态 |
|------|------|------|-------|------|
| **主实验** | 22 实例全算法对比 + Wilcoxon 检验 | all | 5 | ✅ 已完成 |
| **消融实验** | 三层信息素 + ALNS 消融（2×2 设计） | ablation_* | 3 | ✅ 已完成 |
| **田口调优** | 4 组参数 × Prodhon n50 | new | 3 | ✅ 已完成 |
| **ILP 精确基准** | n=20 Gurobi 求解 | ilp | 1 | ✅ 已完成 |
| **K 敏感性** | K 值变化影响（4 张图） | new | 3 | ✅ 已完成 |
| **常州 Case Study** | n=40/80/100 真实数据 | new | 1 | ✅ 已完成 |
| **收敛曲线** | n=50/n=100 双目标收敛图 | all | 5 | ✅ 已完成 |

---

## 主要实验结论

### 主实验（22 实例）

- MO-ACO-ALNS 在 **17/22** 实例上 HV 最优
- vs Improved-NSGA-II：**18/22** 胜出（最强对手）
- Wilcoxon 秩和检验：vs NSGA-II / SPEA2 / MOPSO / MOEA/D 全部 **22 胜 0 负**，p < 0.001
- 规模效应：n=20 HV +0.5%，n=50 +0.1%，n=100 **+3.2%**（vs Imp-NSGA-II）

### 田口参数调优

- **β=5.0** 是唯一极显著因素（贡献率 80.3%）
- 敏感性排序：β ≫ α > m > ρ_max > τ₀ ≈ r_remove > p_alns
- 田口最优组合不如 A 组（-0.35%），正式维持 A 组

### 消融实验

- **三层信息素**：移除后距离退化 8.5%~13.5%（主贡献者）
- **ALNS**：中规模贡献 1.4% 距离改善，大规模维持多样性
- 两机制近似独立（交互效应 < 0.3%）

---

## 项目目录结构

```
毕业论文/
├── README.md                          本文件（项目总览）
├── 答辩准备材料.md                    答辩PPT准备材料
│
├── thesis_code/                       核心代码（详见 thesis_code/README.md）
│   ├── algorithm/                     8+ 算法实现（含消融变体）
│   ├── utils/                         工具模块（problem/loader/visualizer 等）
│   ├── scripts/                       CLI 实验脚本
│   │   ├── run_experiment.py          统一实验框架（所有实验入口）
│   │   ├── run_ilp_n20.py             ILP 唯一独立脚本
│   │   ├── run_taguchi.py             田口参数调优
│   │   ├── run_wilcoxon.py            Wilcoxon 统计检验
│   │   └── regenerate_all.py          论文全部图片一键生成
│   ├── config.py                      统一参数配置（单一真源）
│   └── results/                       实验输出（JSON）
│
├── thesis/                            论文正文（LaTeX）
│   ├── main.tex                       主LaTeX文件（全部章节、附录）
│   ├── main_final.pdf                 最终编译输出PDF
│   └── ref.bib                        参考文献数据库（BibLaTeX）
│
├── thesis_figures/                    论文配图（按子目录分类）
│   ├── case_study/                    常州案例Pareto前沿
│   ├── convergence/                   收敛曲线
│   ├── k_sensitivity/                 K敏感性分析
│   ├── ablation/                      消融实验
│   ├── pareto_comparison/             Prodhon/Barreto Pareto对比
│   ├── ilp_comparison/                ILP精确性验证
│   ├── data_distribution/             数据分布图
│   ├── misc/                          其他（聚类、技术路线等）
│   ├── 技术路线.png
│   └── 算法框架图.png
│
├── 毕业论文参考文献/                   参考文献库（PDF + 笔记）
├── 真实光伏数据分析/                   常州光伏数据 + Prodhon/Barreto 数据集
├── 开题报告正文.docx
└── 刘元辛毕业论文初稿.doc
```

---

## 快速开始

```bash
cd thesis_code
pip install -r requirements.txt

# 全算法对比（正式 5 seed）
python scripts/run_experiment.py --dataset prodhon_n50 --algo all --time-limit 60 --seeds 17,53,89,204,371

# 消融实验
python scripts/run_experiment.py --dataset prodhon_n50 --algo new,moaco --time-limit 60 --seeds 17,53,89

# ILP 精确求解（仅 n=20）
python scripts/run_ilp_n20.py

# 一键生成全部论文图片
python scripts/regenerate_all.py
```

> 详细使用指南见 `thesis_code/README.md`。

---

## 关键设计决策

1. **K 为外生参数**：机场数量由决策者设定，算法不优化 K
2. **三层信息素是主贡献者**：消融实验证明移除后距离退化 8.5%~13.5%，远超 ALNS 的 1.4%
3. **β=5.0 为最关键参数**：田口分析贡献率 80.3%，正式采用 A 组参数
4. **HV 参考点全局固定**：(452000.0, 630.0)，保证跨实验 HV 单调可比
5. **模板方法模式**：基类提供完整框架，子类仅覆盖 hook 方法，无代码重复
6. **固定 10% 差解接受**：不使用 SA 温度衰减，以固定概率接受差解，简单有效
7. **ε-greedy 自适应衰减**：ε(t) = 0.10 - 0.07×(t/T)²，前期探索后期收敛
8. **信息素重启机制**：连续 80 代无 HV 改进则部分重置，避免长期停滞

## 已知问题

- **Bug 4（已知未修）**：5 个对比算法 `_compute_hv_local` 中 `prev_f1=0.0`，导致 gen_log 中 HV 虚高。最终 `stored_hv` 全部正确，不影响论文结论。收敛曲线改用 f1/f2 双目标值绘制以规避此问题。

---

## 算法代码说明

核心算法实现（`thesis_code/algorithm/` 目录下的所有 `.py` 文件）和参数配置（`thesis_code/config.py`）在论文正式发表前**暂不公开**，原因如下：

- 算法实现了论文提出的新型三层信息素架构 + ALNS 混合框架，是研究工作的核心贡献
- 论文正处于投稿/审查阶段，提前公开可能影响发表或导致创意被抄袭

**已公开的内容**（可直接使用）：

| 模块 | 路径 | 说明 |
|------|------|------|
| 问题建模 | `thesis_code/utils/problem.py` | LRPProblem、LRPSolution 核心数据结构 |
| 数据加载 | `thesis_code/utils/prodhon_loader.py` 等 | Prodhon/Barreto/常州数据加载器 |
| 实验脚本 | `thesis_code/scripts/` | 统一实验框架、统计检验 |
| 可视化 | `thesis_code/visualization/` | 论文全部图表生成脚本 |
| 工具函数 | `thesis_code/utils/experiment_utils.py` | HV 计算、Pareto 合并等 |

> 如有学术合作需求，欢迎通过 GitHub Issues 或邮件联系作者。
> 算法代码将在论文正式发表后开放。

## 论文交付物

- **论文正文**: `thesis/main.pdf`（LaTeX 编译，xelatex + biber 链）
- **实验代码**: `thesis_code/` 目录下全部 Python 脚本
- **论文图表**: `thesis_figures/` 62 张 PNG 图（300DPI）
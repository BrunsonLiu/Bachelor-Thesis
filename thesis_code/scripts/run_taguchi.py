"""
田口正交实验（Taguchi Method）— L₂₇(3⁷) 参数调优
====================================================

工程化设计：复用 run_experiment.py 的 run_single / save_experiment_results 等基础设施，
本脚本只负责正交表生成 + 统计分析 + 报告生成。

实验设计:
  - 正交表: L₂₇(3⁷), 7因素3水平, 27组实验
  - 因素: α, β, ρ_max, m(蚂蚁数), p_alns, r_remove, τ₀
  - 噪声因素: 5个随机种子
  - 评价指标: HV (超体积), 望大特性 S/N 比
  - 数据集: Prodhon n=50 (coord50-5-1.dat), 默认60s
  - 总运行次数: 27 × 5 = 135次

用法:
  # 完整田口实验 + 验证
  python run_taguchi.py --seeds 17,53,89,204,371 --validate

  # 只跑田口实验（不跑验证）
  python run_taguchi.py --seeds 17,53,89,204,371

  # 跳过田口实验，只跑验证（需已有 taguchi_analysis.json）
  python run_taguchi.py --skip-taguchi --validate

  # 指定数据集和时间
  python run_taguchi.py --dataset prodhon_n50 --time-limit 60
"""
import scripts  # noqa: F401 — sets up sys.path for thesis_code imports
import os
import sys
import json
import math
import argparse
from datetime import datetime
from typing import List, Dict, Optional

from utils.logging_config import setup_logging, get_logger
logger = get_logger("run_taguchi")

# 复用 run_experiment.py 的基础设施
from scripts.run_experiment import (
    get_problem, get_algorithm_class, run_single,
    get_hv_ref, save_experiment_results, InstanceRecord,
)


# ======================================================================
# L₂₇(3⁷) 正交表 + 因素水平定义
# ======================================================================

FACTORS = ["alpha", "beta", "rho_max", "n_ants", "p_alns", "remove_ratio", "tau0"]

LEVELS = {
    "alpha":       [0.5, 1.0, 2.0],
    "beta":        [1.0, 3.0, 5.0],
    "rho_max":     [0.15, 0.30, 0.45],
    "n_ants":      [15, 30, 60],
    "p_alns":      [0.05, 0.15, 0.30],
    "remove_ratio":[0.10, 0.20, 0.35],
    "tau0":        [0.05, 0.10, 0.20],
}

# L₂₇(3⁷) 标准正交表（每因素每水平出现9次，任意两列交互均衡）
L27_TABLE = [
    [1,1,1,1,1,1,1], [1,1,1,2,2,2,2], [1,1,1,3,3,3,3],
    [1,2,2,1,1,2,3], [1,2,2,2,2,3,1], [1,2,2,3,3,1,2],
    [1,3,3,1,1,3,2], [1,3,3,2,2,1,3], [1,3,3,3,3,2,1],
    [2,1,2,1,3,1,3], [2,1,2,2,1,2,1], [2,1,2,3,2,3,2],
    [2,2,3,1,3,2,2], [2,2,3,2,1,3,3], [2,2,3,3,2,1,1],
    [2,3,1,1,3,3,1], [2,3,1,2,1,1,2], [2,3,1,3,2,2,3],
    [3,1,3,1,2,1,2], [3,1,3,2,3,2,3], [3,1,3,3,1,3,1],
    [3,2,1,1,2,2,1], [3,2,1,2,3,3,2], [3,2,1,3,1,1,3],
    [3,3,2,1,2,3,3], [3,3,2,2,3,1,1], [3,3,2,3,1,2,2],
]


def get_param_combo(exp_num: int) -> Dict:
    """从正交表行号(1-27)获取参数字典"""
    levels = L27_TABLE[exp_num - 1]
    return {factor: LEVELS[factor][levels[i] - 1] for i, factor in enumerate(FACTORS)}


def params_to_overrides(params: Dict) -> Dict:
    """将田口参数映射为 run_single 的 param_overrides 格式
    
    田口因素名 → 算法构造函数参数名 的映射
    """
    return {
        "alpha": params["alpha"],
        "beta": params["beta"],
        "rho_max": params["rho_max"],
        "n_ants": params["n_ants"],
        "alns_prob": params["p_alns"],       # 田口名 → 代码参数名
        "alns_remove_ratio": params["remove_ratio"],
        "tau0": params["tau0"],
    }


# ======================================================================
# 统计分析工具
# ======================================================================

def sn_larger_is_better(values: List[float]) -> float:
    """望大特性信噪比: S/N = -10 * log10(mean(1/y^2))"""
    if not values or any(v <= 0 for v in values):
        return -float('inf')
    return -10.0 * math.log10(sum(1.0 / (v ** 2) for v in values) / len(values))


def range_analysis(sn_values: Dict[int, float]) -> Dict:
    """极差分析 — 返回 {factors: {因素: {level_means, range, best_level, best_value}}, ranking}"""
    result = {}
    for fi, factor in enumerate(FACTORS):
        level_sums = {1: [], 2: [], 3: []}
        for row_idx, row in enumerate(L27_TABLE):
            exp_num = row_idx + 1
            if exp_num in sn_values:
                level_sums[row[fi]].append(sn_values[exp_num])
        level_means = [sum(level_sums[lv]) / len(level_sums[lv]) if level_sums[lv] else 0.0
                       for lv in [1, 2, 3]]
        r = max(level_means) - min(level_means)
        best_lv = level_means.index(max(level_means)) + 1
        result[factor] = {"level_means": level_means, "range": r,
                          "best_level": best_lv, "best_value": LEVELS[factor][best_lv - 1]}
    return {"factors": result,
            "ranking": sorted(FACTORS, key=lambda f: result[f]["range"], reverse=True)}


def anova_analysis(sn_values: Dict[int, float]) -> Dict:
    """单因素方差分析 — 返回 {factors, error, total}"""
    all_sn = list(sn_values.values())
    grand_mean = sum(all_sn) / len(all_sn) if all_sn else 0.0
    total_ss = sum((v - grand_mean) ** 2 for v in all_sn)
    total_df = len(all_sn) - 1

    factor_results = {}
    explained_ss = 0.0
    for fi, factor in enumerate(FACTORS):
        level_groups = {1: [], 2: [], 3: []}
        for row_idx, row in enumerate(L27_TABLE):
            exp_num = row_idx + 1
            if exp_num in sn_values:
                level_groups[row[fi]].append(sn_values[exp_num])
        ss = sum(len(level_groups[lv]) * (sum(level_groups[lv]) / len(level_groups[lv]) - grand_mean) ** 2
                 for lv in [1, 2, 3] if level_groups[lv])
        df = 2
        ms = ss / df if df > 0 else 0.0
        factor_results[factor] = {"SS": round(ss, 2), "df": df, "MS": round(ms, 2)}
        explained_ss += ss

    error_ss = total_ss - explained_ss
    error_df = max(total_df - len(FACTORS) * 2, 1)
    error_ms = error_ss / error_df if error_df > 0 else 0.0

    for factor in FACTORS:
        fi = factor_results[factor]
        fi["F"] = round(fi["MS"] / error_ms, 2) if error_ms > 0 else 0.0
        fi["contribution_pct"] = round(fi["SS"] / total_ss * 100, 1) if total_ss > 0 else 0.0

    return {
        "factors": factor_results,
        "error": {"SS": round(error_ss, 2), "df": error_df, "MS": round(error_ms, 2)},
        "total": {"SS": round(total_ss, 2), "df": total_df},
        "error_contribution_pct": round(error_ss / total_ss * 100, 1) if total_ss > 0 else 0.0,
    }


# ======================================================================
# 主效应图
# ======================================================================

def plot_main_effects(range_result: Dict, output_path: str):
    """绘制田口主效应图"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    axes_flat = axes.flatten()
    ranking = range_result["ranking"]

    labels = {"alpha": r"$\alpha$", "beta": r"$\beta$", "rho_max": r"$\rho_{max}$",
              "n_ants": r"$m$", "p_alns": r"$p_{alns}$",
              "remove_ratio": r"$r_{remove}$", "tau0": r"$\tau_0$"}

    for idx, factor in enumerate(FACTORS):
        ax = axes_flat[idx]
        info = range_result["factors"][factor]
        means = info["level_means"]
        ax.plot([1, 2, 3], means, 'o-', color='#2196F3', linewidth=2, markersize=8)
        ax.axhline(y=sum(means) / 3, color='gray', linestyle='--', alpha=0.5)
        ax.set_xticks([1, 2, 3])
        ax.set_xticklabels([str(LEVELS[factor][i]) for i in range(3)], fontsize=9)
        ax.set_xlabel(labels.get(factor, factor), fontsize=11)
        ax.set_ylabel("S/N (dB)", fontsize=10)
        rank = ranking.index(factor) + 1
        ax.set_title(f"#{rank} R={info['range']:.2f}", fontsize=10, fontweight='bold')
        ax.plot(info["best_level"], means[info["best_level"] - 1], 'r*', markersize=15, zorder=5)
        ax.grid(True, alpha=0.3)

    axes_flat[7].set_visible(False)
    plt.suptitle("Taguchi L27(3^7) Main Effects Plot (S/N Ratio)", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


# ======================================================================
# 报告生成
# ======================================================================

def generate_report(sn_detail: Dict, range_result: Dict, anova_result: Dict,
                    best_params: Dict, current_params: Dict, seeds: List[int],
                    time_limit: int) -> str:
    """生成 Markdown 格式的田口实验报告"""
    lines = [
        "# Taguchi L27(3^7) Report",
        "",
        f"**Date**: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"**Seeds**: {', '.join(map(str, seeds))} ({len(seeds)} seeds)",
        f"**Time limit**: {time_limit}s per run",
        f"**Total runs**: 27 x {len(seeds)} = {27 * len(seeds)}",
        "",
        "## 1. S/N Ratio per Experiment",
        "",
        "| # | alpha | beta | rho_max | m | p_alns | r_remove | tau0 | S/N(dB) | HV_mean(M) | HV_std(M) | f1_best(km) | f2_best(min) |",
        "|---|-------|------|---------|---|--------|----------|------|---------|-----------|-----------|-------------|-------------|",
    ]
    for exp_num in range(1, 28):
        p = get_param_combo(exp_num)
        d = sn_detail[exp_num]
        lines.append(
            f"| {exp_num} | {p['alpha']} | {p['beta']} | {p['rho_max']} | "
            f"{p['n_ants']} | {p['p_alns']} | {p['remove_ratio']} | {p['tau0']} | "
            f"{d['sn_ratio']:.2f} | {d['hv_mean'] / 1e6:.2f} | {d['hv_std'] / 1e6:.3f} | "
            f"{d['f1_best'] / 1000:.2f} | {d['f2_best']:.1f} |"
        )

    lines += ["", "## 2. Range Analysis", "",
              "| Rank | Factor | Level1(dB) | Level2(dB) | Level3(dB) | Range | Best | Current |",
              "|------|--------|------------|------------|------------|-------|------|---------|"]
    for rank, factor in enumerate(range_result["ranking"], 1):
        info = range_result["factors"][factor]
        cur = current_params[factor]
        best = info["best_value"]
        mark = " (same)" if cur == best else f" -> {best}"
        lines.append(
            f"| {rank} | {factor} | {info['level_means'][0]:.2f} | {info['level_means'][1]:.2f} | "
            f"{info['level_means'][2]:.2f} | {info['range']:.2f} | {best} | {cur}{mark} |"
        )

    lines += ["", "## 3. ANOVA", "",
              "| Factor | SS | df | MS | F | Contribution(%) | Significance |",
              "|--------|-----|----|-----|-----|----------------|-------------|"]
    for factor in FACTORS:
        fi = anova_result["factors"][factor]
        sig = "***" if fi["F"] > 6.93 else "**" if fi["F"] > 3.89 else "*" if fi["F"] > 2.61 else ""
        lines.append(f"| {factor} | {fi['SS']:.2f} | {fi['df']} | {fi['MS']:.2f} | "
                     f"{fi['F']:.2f} | {fi['contribution_pct']:.1f} | {sig} |")
    err = anova_result["error"]
    lines.append(f"| Error | {err['SS']:.2f} | {err['df']} | {err['MS']:.2f} | - | "
                 f"{anova_result['error_contribution_pct']:.1f} | - |")
    lines += ["", "> F critical: F_0.01(2,inf)=6.93, F_0.05(2,inf)=3.89, F_0.10(2,inf)=2.61"]

    lines += ["", "## 4. Parameter Decision", "",
              "| Parameter | Current(A) | Taguchi Best | Change |",
              "|-----------|------------|-------------|--------|"]
    for factor in FACTORS:
        cur = current_params[factor]
        best = best_params[factor]
        change = "same" if cur == best else f"{cur} -> {best}"
        lines.append(f"| {factor} | {cur} | {best} | {change} |")

    ranking_str = " > ".join(f"{f}(R={range_result['factors'][f]['range']:.2f})"
                             for f in range_result["ranking"])
    lines += ["", "### Sensitivity Ranking", "", f"**{ranking_str}**", ""]
    return "\n".join(lines)


# ======================================================================
# 田口实验主流程
# ======================================================================

def run_taguchi(seeds: List[int], time_limit: int = 60,
                dataset: str = "prodhon_n50", instance_file: str = None,
                output_dir: str = "results/taguchi") -> Dict:
    """执行完整的田口正交实验，复用 run_experiment.run_single"""
    
    os.makedirs(output_dir, exist_ok=True)
    prob, k, inst_name = get_problem(dataset, instance_file=instance_file)
    algo_class = get_algorithm_class("new")  # MOACOAlgorithmWithALNS

    total_runs = len(L27_TABLE) * len(seeds)
    logger.info("=" * 60)
    logger.info("Taguchi L27(3^7): %d experiments x %d seeds = %d runs",
                len(L27_TABLE), len(seeds), total_runs)
    logger.info("Dataset: %s (n=%d, K=%d), time_limit=%ds", dataset, prob.n_tasks, k, time_limit)
    logger.info("=" * 60)

    # 用 InstanceRecord 复用标准存储格式（27组实验视为27个"算法"）
    inst = InstanceRecord(
        instance_name=inst_name, dataset_source="prodhon",
        n_tasks=prob.n_tasks, n_airports=prob.n_airports,
        K=k, time_limit=time_limit,
    )

    all_hvs = {}       # {exp_num: [hv_per_seed]}
    sn_detail = {}     # {exp_num: {sn_ratio, hv_mean, hv_std, f1_best, f2_best}}
    completed = 0

    for row_idx in range(len(L27_TABLE)):
        exp_num = row_idx + 1
        params = get_param_combo(exp_num)
        overrides = params_to_overrides(params)
        label = f"T#{exp_num}"

        logger.info("--- T#%d: a=%.1f b=%.1f rho=%.2f m=%d p=%.2f r=%.2f t=%.2f ---",
                    exp_num, params["alpha"], params["beta"], params["rho_max"],
                    params["n_ants"], params["p_alns"], params["remove_ratio"], params["tau0"])

        for seed_idx, seed in enumerate(seeds):
            record, gen_log, alns_stats = run_single(
                algo_class, prob, k, time_limit, seed,
                run_id=seed_idx, algo_name="new",
                param_overrides=overrides,
            )
            record.algorithm = label
            record.gen_log = gen_log
            record.alns_stats = alns_stats
            inst.add_run(label, record)

            completed += 1
            logger.info("  Seed %d: HV=%.0f, f1=%.1fkm, f2=%.1fmin (%d/%d)",
                        seed, record.hv, record.best_f1 / 1000, record.best_f2,
                        completed, total_runs)

        # 汇总该组实验
        runs = inst.algorithms[label]
        hvs = [r.hv for r in runs]
        f1s = [r.best_f1 for r in runs if r.best_f1 < float('inf')]
        f2s = [r.best_f2 for r in runs if r.best_f2 < float('inf')]
        all_hvs[exp_num] = hvs
        sn_detail[exp_num] = {
            "hvs": hvs,
            "hv_mean": sum(hvs) / len(hvs),
            "hv_std": (sum((h - sum(hvs) / len(hvs)) ** 2 for h in hvs) / len(hvs)) ** 0.5 if len(hvs) > 1 else 0,
            "sn_ratio": sn_larger_is_better(hvs),
            "f1_best": min(f1s) if f1s else float('inf'),
            "f2_best": min(f2s) if f2s else float('inf'),
            "f1_mean": sum(f1s) / len(f1s) if f1s else float('inf'),
            "f2_mean": sum(f2s) / len(f2s) if f2s else float('inf'),
        }

    # ---- 统计分析 ----
    sn_values = {n: sn_detail[n]["sn_ratio"] for n in range(1, 28)}
    range_result = range_analysis(sn_values)
    anova_result = anova_analysis(sn_values)
    best_params = {f: range_result["factors"][f]["best_value"] for f in FACTORS}

    from config import ACOConfig, ALNSConfig
    current_params = {
        "alpha": ACOConfig.alpha, "beta": ACOConfig.beta,
        "rho_max": ACOConfig.rho_max, "n_ants": ACOConfig.n_ants,
        "p_alns": ALNSConfig.trigger_prob, "remove_ratio": ALNSConfig.remove_ratio,
        "tau0": ACOConfig.tau0,
    }

    # ---- 保存结果 ----
    # 1. 标准格式（和主实验一致，含完整Pareto解集、gen_log等）
    json_path = save_experiment_results(
        [inst], output_dir=output_dir, prefix="exp_taguchi_L27",
        extra_meta={"experiment": "Taguchi_L27", "seeds": seeds,
                    "L27_table": L27_TABLE, "factors": FACTORS, "levels": LEVELS},
    )
    logger.info("Standard results saved: %s", json_path)

    # 2. 分析结果（极差+ANOVA+最优组合）
    analysis = {
        "timestamp": datetime.now().isoformat(),
        "seeds": seeds,
        "current_params": current_params,
        "range_analysis": {
            f: {"level_means": range_result["factors"][f]["level_means"],
                "range": range_result["factors"][f]["range"],
                "best_level": range_result["factors"][f]["best_level"],
                "best_value": range_result["factors"][f]["best_value"]}
            for f in FACTORS
        },
        "anova": anova_result,
        "best_params": best_params,
        "sensitivity_ranking": range_result["ranking"],
        "param_changes": {
            f: {"current": current_params[f], "taguchi_best": best_params[f],
                "changed": current_params[f] != best_params[f]}
            for f in FACTORS
        },
        "per_experiment": {
            str(n): {"params": get_param_combo(n),
                     "hvs": sn_detail[n]["hvs"],
                     "hv_mean": sn_detail[n]["hv_mean"],
                     "hv_std": sn_detail[n]["hv_std"],
                     "sn_ratio": sn_detail[n]["sn_ratio"],
                     "f1_best": sn_detail[n]["f1_best"],
                     "f2_best": sn_detail[n]["f2_best"],
                     "f1_mean": sn_detail[n]["f1_mean"],
                     "f2_mean": sn_detail[n]["f2_mean"]}
            for n in range(1, 28)
        },
    }
    analysis_path = os.path.join(output_dir, "taguchi_analysis.json")
    with open(analysis_path, 'w', encoding='utf-8') as f:
        json.dump(analysis, f, indent=2, ensure_ascii=False, default=float)
    logger.info("Analysis saved: %s", analysis_path)

    # 3. Markdown 报告
    report = generate_report(sn_detail, range_result, anova_result,
                            best_params, current_params, seeds, time_limit)
    report_path = os.path.join(output_dir, "taguchi_report.md")
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report)
    logger.info("Report saved: %s", report_path)

    # 4. 主效应图
    try:
        plot_main_effects(range_result, os.path.join(output_dir, "taguchi_main_effects.png"))
        logger.info("Main effects plot saved")
    except Exception as e:
        logger.warning("Plot failed: %s", e)

    # 打印摘要
    logger.info("\n" + "=" * 60)
    logger.info("Range Analysis (sorted by range):")
    for rank, f in enumerate(range_result["ranking"], 1):
        info = range_result["factors"][f]
        logger.info("  #%d %s: R=%.2f, best=%s (level %d)",
                    rank, f, info["range"], info["best_value"], info["best_level"])
    logger.info("\nANOVA:")
    for f in FACTORS:
        fi = anova_result["factors"][f]
        sig = "***" if fi["F"] > 6.93 else "**" if fi["F"] > 3.89 else "*" if fi["F"] > 2.61 else ""
        logger.info("  %s: F=%.2f%s, contrib=%.1f%%", f, fi["F"], sig, fi["contribution_pct"])
    logger.info("\nBest params: %s", best_params)
    logger.info("Current params: %s", current_params)
    logger.info("=" * 60)

    return analysis


# ======================================================================
# 验证实验：田口最优 vs 当前A组
# ======================================================================

def run_validation(best_params: Dict, seeds: List[int], time_limit: int = 60,
                   output_dir: str = "results/taguchi"):
    """在多数据集上验证田口最优参数 vs 当前A组参数"""

    datasets = ["prodhon_n20", "prodhon_n50", "prodhon_n100"]
    from config import ACOConfig, ALNSConfig
    current_overrides = params_to_overrides({
        "alpha": ACOConfig.alpha, "beta": ACOConfig.beta,
        "rho_max": ACOConfig.rho_max, "n_ants": ACOConfig.n_ants,
        "p_alns": ALNSConfig.trigger_prob, "remove_ratio": ALNSConfig.remove_ratio,
        "tau0": ACOConfig.tau0,
    })
    taguchi_overrides = params_to_overrides(best_params)
    algo_class = get_algorithm_class("new")

    results = {}
    for dataset in datasets:
        prob, k, inst_name = get_problem(dataset)
        tl = 120 if prob.n_tasks >= 100 else time_limit
        logger.info("Validating %s (n=%d, K=%d, tl=%ds)", dataset, prob.n_tasks, k, tl)

        for label, overrides in [("current_A", current_overrides), ("taguchi_best", taguchi_overrides)]:
            hvs, f1s, f2s = [], [], []
            for seed in seeds:
                record, _, _ = run_single(algo_class, prob, k, tl, seed,
                                          algo_name="new", param_overrides=overrides)
                hvs.append(record.hv)
                if record.best_f1 < float('inf'):
                    f1s.append(record.best_f1)
                if record.best_f2 < float('inf'):
                    f2s.append(record.best_f2)

            results[f"{dataset}_{label}"] = {
                "hv_mean": sum(hvs) / len(hvs), "hv_std": ...,
                "f1_mean": sum(f1s) / len(f1s) if f1s else 0,
                "f2_mean": sum(f2s) / len(f2s) if f2s else 0,
                "f1_best": min(f1s) if f1s else 0, "f2_best": min(f2s) if f2s else 0,
            }
            results[f"{dataset}_{label}"]["hv_std"] = (
                (sum((h - sum(hvs) / len(hvs)) ** 2 for h in hvs) / len(hvs)) ** 0.5
                if len(hvs) > 1 else 0)

    # 对比表
    logger.info("\n" + "=" * 60)
    logger.info("Validation: Current A vs Taguchi Best")
    logger.info("=" * 60)
    comparison = {}
    for dataset in datasets:
        ca = results[f"{dataset}_current_A"]
        tb = results[f"{dataset}_taguchi_best"]
        hv_diff = (tb["hv_mean"] - ca["hv_mean"]) / ca["hv_mean"] * 100 if ca["hv_mean"] > 0 else 0
        f1_diff = (ca["f1_mean"] - tb["f1_mean"]) / ca["f1_mean"] * 100 if ca["f1_mean"] > 0 else 0
        f2_diff = (ca["f2_mean"] - tb["f2_mean"]) / ca["f2_mean"] * 100 if ca["f2_mean"] > 0 else 0
        comparison[dataset] = {
            "hv_diff_pct": round(hv_diff, 2),
            "f1_diff_pct": round(f1_diff, 2),   # 正=田口更优
            "f2_diff_pct": round(f2_diff, 2),
            "current_A": ca, "taguchi_best": tb,
        }
        logger.info("%s: HV %+.1f%%, f1 %+.1f%%, f2 %+.1f%%",
                    dataset, hv_diff, f1_diff, f2_diff)

    val_path = os.path.join(output_dir, "taguchi_validation.json")
    with open(val_path, 'w', encoding='utf-8') as f:
        json.dump(comparison, f, indent=2, ensure_ascii=False, default=float)
    logger.info("Validation saved: %s", val_path)

    return comparison


# ======================================================================
# CLI 入口
# ======================================================================

def main():
    parser = argparse.ArgumentParser(description="Taguchi L27(3^7) Parameter Tuning")
    parser.add_argument("--seeds", default="17,53,89,204,371", help="5 seeds (comma-separated)")
    parser.add_argument("--time-limit", type=int, default=60)
    parser.add_argument("--dataset", default="prodhon_n50")
    parser.add_argument("--instance", default=None)
    parser.add_argument("--validate", action="store_true", help="Run validation after Taguchi")
    parser.add_argument("--validate-seeds", default="17,53,89,204,371")
    parser.add_argument("--output", default="results/taguchi")
    parser.add_argument("--skip-taguchi", action="store_true",
                        help="Skip Taguchi, only run validation (needs taguchi_analysis.json)")
    args = parser.parse_args()

    setup_logging(level="INFO")
    seeds = [int(s) for s in args.seeds.split(",")]

    if not args.skip_taguchi:
        analysis = run_taguchi(seeds=seeds, time_limit=args.time_limit,
                               dataset=args.dataset, instance_file=args.instance,
                               output_dir=args.output)
        best_params = analysis["best_params"]
    else:
        with open(os.path.join(args.output, "taguchi_analysis.json"), 'r', encoding='utf-8') as f:
            best_params = json.load(f)["best_params"]

    if args.validate:
        val_seeds = [int(s) for s in args.validate_seeds.split(",")]
        run_validation(best_params=best_params, seeds=val_seeds,
                       time_limit=args.time_limit, output_dir=args.output)


if __name__ == "__main__":
    main()

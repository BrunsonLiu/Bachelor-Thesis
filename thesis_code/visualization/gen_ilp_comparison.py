#!/usr/bin/env python3
"""生成论文5.7节 ILP精确性验证对比图 — 学术风格（单图版）

生成单张 Pareto 前沿对比图：
- coord20-5-1 和 coord20-5-2 各一个子图（1行2列），共用一张图
- 展示 ILP 精确解 + ACO-ALNS 5 seed 合并非支配前沿
- 合并流程: 合并 → 非支配筛选 → 去重（复用 experiment_utils.merge_pareto_front）
- 风格与 gen_convergence_figures.py 对齐
"""

import json
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from typing import List, Tuple

from utils.result_visualizer import FONT_SIZES

# ====== 学术风格设置 ======
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = FONT_SIZES['base']
plt.rcParams['axes.linewidth'] = 1.0
plt.rcParams['xtick.direction'] = 'in'
plt.rcParams['ytick.direction'] = 'in'
plt.rcParams['xtick.major.width'] = 0.8
plt.rcParams['ytick.major.width'] = 0.8
plt.rcParams['legend.framealpha'] = 0.9
plt.rcParams['legend.edgecolor'] = '0.7'

# 统一颜色
COLOR_ILP = '#d62728'
COLOR_ACO = '#1f77b4'

# HV 参考点（与主实验一致）
HV_REF = (452000.0, 630.0)


def compute_hv(solutions: List[Tuple[float, float]], ref: Tuple[float, float] = HV_REF) -> float:
    """2D 超体积指标计算"""
    sols = sorted(solutions, key=lambda s: s[0])
    hv = 0.0
    prev_f2 = ref[1]
    for f1, f2 in sols:
        if f1 < ref[0] and f2 < ref[1]:
            hv += (ref[0] - f1) * (prev_f2 - f2)
            prev_f2 = f2
    return hv


def filter_non_dominated(solutions: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """全局非支配筛选 + 去重（与 experiment_utils.merge_pareto_front 一致）"""
    # Step 1: 按 f1 排序，维护 f2 最小值，剔除被支配解
    sorted_sols = sorted(solutions, key=lambda s: (s[0], s[1]))
    non_dominated = []
    best_f2 = float('inf')
    for sol in sorted_sols:
        if sol[1] < best_f2:
            non_dominated.append(sol)
            best_f2 = sol[1]

    # Step 2: 去重（目标值完全相同）
    unique = []
    seen = set()
    for sol in non_dominated:
        key = (round(sol[0], 4), round(sol[1], 4))
        if key not in seen:
            unique.append(sol)
            seen.add(key)

    return unique


def load_data():
    """加载 ILP 和 ACO-ALNS 数据（120s×3seed 重跑版）"""
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    results_dir = os.path.join(base_dir, 'results')
    ilp_file = os.path.join(results_dir, 'ilp', 'ilp_prodhon_n20_1775800333.json')
    # 120s 重跑结果（两个文件，分别对应 coord20-5-1 和 coord20-5-2）
    aco_file_1 = os.path.join(results_dir, 'main_experiment', 'exp_prodhon_n20_20260410_182638.json')
    aco_file_2 = os.path.join(results_dir, 'main_experiment', 'exp_prodhon_n20_20260410_190226.json')

    with open(ilp_file, 'r', encoding='utf-8') as f:
        ilp_data = json.load(f)
    with open(aco_file_1, 'r', encoding='utf-8') as f:
        aco_data_1 = json.load(f)
    with open(aco_file_2, 'r', encoding='utf-8') as f:
        aco_data_2 = json.load(f)

    # 合并两个ACO结果文件
    all_instances = aco_data_1['instances'] + aco_data_2['instances']
    main_inst_map = {inst['instance_name']: inst for inst in all_instances}
    return ilp_data, main_inst_map


def plot_ilp_comparison(save_path: str = None):
    """绘制 ILP vs ACO-ALNS Pareto 前沿对比图（1行2列，单图）"""
    ilp_data, main_inst_map = load_data()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 6))

    instances_info = []

    for ilp_key, ilp_inst in ilp_data.items():
        base = ilp_key.replace('prodhon_', '')
        main_key = f'{base}_K2'
        if main_key not in main_inst_map:
            continue
        main_inst = main_inst_map[main_key]

        # ILP Pareto 解（f1_m: meters, f2_min: minutes）
        ilp_sols = [(s['f1_m'], s['f2_min']) for s in ilp_inst['solutions']]
        ilp_hv = compute_hv(ilp_sols)

        # ACO-ALNS 5 seed: 合并 → 非支配筛选 → 去重
        new_runs = main_inst['algorithms']['ACO-ALNS']
        aco_raw = []
        seed_hvs = []
        for run in new_runs:
            sols = [(s['f1'], s['f2']) for s in run['solutions']]
            seed_hvs.append(compute_hv(sols))
            aco_raw.extend(sols)

        aco_merged = filter_non_dominated(aco_raw)
        aco_merged_hv = compute_hv(aco_merged)
        aco_mean_hv = np.mean(seed_hvs)

        print(f'  {base}: 5 seed 合并 {len(aco_raw)} 个解 → '
              f'非支配筛选 {len(aco_merged)} 个解')

        instances_info.append({
            'name': base,
            'ilp_sols': ilp_sols,
            'ilp_hv': ilp_hv,
            'aco_merged': aco_merged,
            'aco_merged_hv': aco_merged_hv,
            'aco_mean_hv': aco_mean_hv,
            'seed_hvs': seed_hvs,
            'n_raw': len(aco_raw),
        })

    for idx, (ax, info) in enumerate(zip([ax1, ax2], instances_info)):
        ilp_sols = info['ilp_sols']
        aco_merged = info['aco_merged']

        # ILP Pareto 前沿线 + 点
        ilp_f1 = [s[0] / 1000 for s in ilp_sols]
        ilp_f2 = [s[1] for s in ilp_sols]
        ilp_sorted = sorted(zip(ilp_f1, ilp_f2))
        ax.plot([s[0] for s in ilp_sorted], [s[1] for s in ilp_sorted],
                '--', color=COLOR_ILP, alpha=0.5, linewidth=1.5, zorder=4)
        ax.scatter(ilp_f1, ilp_f2, c=COLOR_ILP, s=100, marker='*',
                   edgecolors='black', linewidths=0.8, zorder=6, label='ILP 精确解')

        # ACO 合并非支配前沿线 + 点
        aco_f1 = [s[0] / 1000 for s in aco_merged]
        aco_f2 = [s[1] for s in aco_merged]
        aco_sorted = sorted(zip(aco_f1, aco_f2))
        ax.plot([s[0] for s in aco_sorted], [s[1] for s in aco_sorted],
                '-', color=COLOR_ACO, alpha=0.5, linewidth=1.5, zorder=3)
        ax.scatter(aco_f1, aco_f2, c=COLOR_ACO, s=36, marker='o',
                   edgecolors='gray', linewidths=0.3, alpha=0.7, zorder=5,
                   label=f'ACO-ALNS ({len(aco_merged)} sols)')

        # 坐标轴
        ax.set_xlabel('总飞行距离 $f_1$ (km)', fontsize=FONT_SIZES['label'])
        ax.set_ylabel('巡检完成时间 $f_2$ (min)', fontsize=FONT_SIZES['label'])
        ax.legend(fontsize=FONT_SIZES['legend'], loc='upper right', framealpha=0.95)
        ax.grid(True, alpha=0.25, linestyle='--', linewidth=0.5)
        ax.tick_params(axis='both', which='major', labelsize=FONT_SIZES['tick'])

        # 子图标题
        ax.set_title(f'({chr(97 + idx)}) {info["name"]}', fontsize=FONT_SIZES['subtitle'], fontweight='bold')

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight',
                    facecolor='white', edgecolor='none')
        print(f"[OK] ILP对比图: {save_path}")
    plt.close()


def main():
    if sys.platform == 'win32':
        try:
            sys.stdout.reconfigure(encoding='utf-8')
            sys.stderr.reconfigure(encoding='utf-8')
        except Exception:
            pass

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    project_root = os.path.dirname(base_dir)
    fig_dir = os.path.join(project_root, 'thesis_figures', 'ilp_comparison')
    save_path = os.path.join(fig_dir, 'ilp_comparison_pareto.png')

    print('===== ILP vs ACO-ALNS Pareto前沿对比 =====\n')

    plot_ilp_comparison(save_path)

    # 打印汇总数据
    ilp_data, main_inst_map = load_data()
    print('\n===== 数据汇总（非支配筛选后） =====')
    for ilp_key, ilp_inst in ilp_data.items():
        base = ilp_key.replace('prodhon_', '')
        main_key = f'{base}_K2'
        if main_key not in main_inst_map:
            continue
        main_inst = main_inst_map[main_key]
        ilp_sols = [(s['f1_m'], s['f2_min']) for s in ilp_inst['solutions']]
        ilp_hv = compute_hv(ilp_sols)

        new_runs = main_inst['algorithms']['ACO-ALNS']
        aco_raw = []
        seed_hvs = []
        for run in new_runs:
            sols = [(s['f1'], s['f2']) for s in run['solutions']]
            seed_hvs.append(compute_hv(sols))
            aco_raw.extend(sols)

        aco_merged = filter_non_dominated(aco_raw)
        aco_merged_hv = compute_hv(aco_merged)
        aco_mean_hv = np.mean(seed_hvs)

        ilp_best_f1 = min(s[0] for s in ilp_sols) / 1000
        ilp_best_f2 = min(s[1] for s in ilp_sols)
        aco_best_f1 = min(s[0] for s in aco_merged) / 1000
        aco_best_f2 = min(s[1] for s in aco_merged)

        print(f'\n  {base}:')
        print(f'    ILP:       f1={ilp_best_f1:.2f}km, f2={ilp_best_f2:.2f}min, '
              f'HV={ilp_hv/1e6:.2f}M ({len(ilp_sols)} sols)')
        print(f'    ACO 合并:  f1={aco_best_f1:.2f}km, f2={aco_best_f2:.2f}min, '
              f'HV={aco_merged_hv/1e6:.2f}M ({len(aco_merged)} sols)')
        print(f'    ACO 均值:  mean_HV={aco_mean_hv/1e6:.2f}M ({len(new_runs)} seeds)')
        print(f'    f1 gap: {(aco_best_f1-ilp_best_f1)/ilp_best_f1*100:+.2f}%')
        print(f'    f2 gap: {(aco_best_f2-ilp_best_f2)/ilp_best_f2*100:+.2f}%')
        print(f'    HV gap (merged): {(aco_merged_hv-ilp_hv)/ilp_hv*100:+.3f}%')
        print(f'    HV gap (mean):   {(aco_mean_hv-ilp_hv)/ilp_hv*100:+.3f}%')

    print('\n===== 完成 =====')


if __name__ == '__main__':
    main()

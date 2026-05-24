#!/usr/bin/env python3
"""生成论文主实验 Pareto 前沿对比图 — 学术风格

基于现有实验结果JSON，生成多算法Pareto前沿对比图：
- Prodhon: n=50 (coord50-5-1) + n=100 (coord100-10-3)
- Barreto: Christ75 + Or117

核心流程（复用现有工具）：
  1. 加载实验结果 JSON
  2. 对每个算法合并5 seed → merge_pareto_front() [experiment_utils]
  3. 全局非支配筛选 + 去重
  4. 绘制多算法同图对比

依赖:
  - utils/experiment_utils.merge_pareto_front() 合并+去支配
  - 与 gen_convergence_figures.py / gen_ilp_comparison.py 风格对齐
"""

import json
import os
import glob
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple

from utils.experiment_utils import merge_pareto_front
from utils.result_visualizer import FONT_SIZES, ALGO_COLORS, ALGO_MARKERS

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE_DIR, 'results')

# ====== 学术风格设置 ======
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = FONT_SIZES['base'] + 5
plt.rcParams['axes.linewidth'] = 1.0
plt.rcParams['xtick.direction'] = 'in'
plt.rcParams['ytick.direction'] = 'in'
plt.rcParams['xtick.major.width'] = 0.8
plt.rcParams['ytick.major.width'] = 0.8
plt.rcParams['legend.framealpha'] = 0.9
plt.rcParams['legend.edgecolor'] = '0.7'

# n=50/n=100 跑了6个算法，Barreto 也是6个（无MO-ACO）
PRODHON_ALGO_ORDER = ['ACO-ALNS', 'Improved-NSGA-II', 'NSGA-II', 'SPEA2', 'MOPSO', 'MOEA/D']
BARRETO_ALGO_ORDER = ['ACO-ALNS', 'Improved-NSGA-II', 'NSGA-II', 'SPEA2', 'MOPSO', 'MOEA/D']

ALGO_LABELS = {
    'ACO-ALNS': 'ACO-ALNS',
    'Improved-NSGA-II': 'Imp-NSGA-II',
    'NSGA-II': 'NSGA-II',
    'SPEA2': 'SPEA2',
    'MOPSO': 'MOPSO',
    'MOEA/D': 'MOEA/D',
}

# HV 参考点（全局固定）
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


def find_result_file(pattern: str) -> str:
    """在 results/main_experiment 目录下匹配主实验结果文件"""
    # 优先在 main_experiment 子目录查找（排除 ablation / ilp 等其他目录）
    main_dir = os.path.join(RESULTS_DIR, 'main_experiment')
    matches = glob.glob(os.path.join(main_dir, pattern))
    if not matches:
        # fallback: 全局搜索
        matches = glob.glob(os.path.join(RESULTS_DIR, '*', pattern))
    if matches:
        return matches[0]
    return None


def load_merged_front(json_path: str, instance_idx: int, algo_name: str):
    """加载单个算法的合并非支配前沿（复用 experiment_utils.merge_pareto_front）

    Returns:
        List[Tuple[f1, f2]] — 合并+去支配后的解列表，空列表表示无数据
    """
    merged = merge_pareto_front(json_path, instance_idx=instance_idx, algorithm=algo_name)
    if not merged:
        return []
    return [(s['f1'], s['f2']) for s in merged]


def plot_multi_pareto(
    json_path: str,
    instance_key: str,
    instance_idx: int,
    algo_order: List[str],
    title: str,
    save_path: str,
    figsize: Tuple[int, int] = (11, 8),
):
    """绘制单实例多算法 Pareto 前沿对比图

    Args:
        json_path: 结果JSON路径
        instance_key: 实例名标识（用于打印）
        instance_idx: 实例索引
        algo_order: 算法绘制顺序
        title: 子图标题
        save_path: 保存路径
    """
    fig, ax = plt.subplots(figsize=figsize)

    has_data = False
    for algo_name in algo_order:
        sols = load_merged_front(json_path, instance_idx, algo_name)
        if not sols:
            print(f"  [跳过] {algo_name}: 无数据")
            continue
        has_data = True

        f1s = [s[0] / 1000 for s in sols]   # m → km
        f2s = [s[1] for s in sols]            # min

        # 按 f1 排序连线
        sorted_pairs = sorted(zip(f1s, f2s))
        f1_sorted, f2_sorted = zip(*sorted_pairs)

        color = ALGO_COLORS.get(algo_name, '#888888')
        marker = ALGO_MARKERS[algo_order.index(algo_name) % len(ALGO_MARKERS)] if algo_name in algo_order else 'o'
        label = ALGO_LABELS.get(algo_name, algo_name)

        ax.scatter(f1_sorted, f2_sorted, c=color, marker=marker,
                   s=70, alpha=0.85, edgecolors='black', linewidths=0.4,
                   label=f'{label} ({len(sols)})', zorder=3)
        ax.plot(f1_sorted, f2_sorted, c=color, linewidth=1.8,
                alpha=0.55, linestyle='-', zorder=2)

    if not has_data:
        print(f"  [警告] {instance_key}: 所有算法均无数据!")
        plt.close()
        return

    ax.set_xlabel('总飞行距离 $f_1$ (km)', fontsize=FONT_SIZES['label'] + 5)
    ax.set_ylabel('巡检完成时间 $f_2$ / $C_{max}$ (min)', fontsize=FONT_SIZES['label'] + 5)
    ax.set_title(title, fontsize=FONT_SIZES['title'] + 4, fontweight='bold')
    ax.legend(fontsize=FONT_SIZES['legend'] + 4, loc='upper right', framealpha=0.95,
              ncol=2 if len(algo_order) > 4 else 1)
    ax.grid(True, alpha=0.25, linestyle='--', linewidth=0.5)
    ax.tick_params(axis='both', which='major', labelsize=FONT_SIZES['tick'] + 5)

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight',
                    facecolor='white', edgecolor='none')
        print(f"  [保存] {save_path}")
    plt.close()


def main():
    if sys.platform == 'win32':
        try:
            sys.stdout.reconfigure(encoding='utf-8')
            sys.stderr.reconfigure(encoding='utf-8')
        except Exception:
            pass

    project_root = os.path.dirname(BASE_DIR)
    fig_base = os.path.join(project_root, 'thesis_figures', 'pareto_comparison')

    print('=' * 60)
    print('  多算法 Pareto 前沿对比图生成')
    print('  流程: 5 seed 合并 → 非支配筛选 → 去重 → 绘图')
    print('=' * 60)

    # ================================================================
    # 1. Prodhon n=50: coord50-5-1
    # ================================================================
    print('\n--- Prodhon n=50 (coord50-5-1) ---')
    n50_file = find_result_file('exp_prodhon_n50_*.json')
    if n50_file:
        plot_multi_pareto(
            json_path=n50_file,
            instance_key='coord50-5-1_K3',
            instance_idx=0,  # coord50-5-1 是第一个实例
            algo_order=PRODHON_ALGO_ORDER,
            title='(a) coord50-5-1 ($n$=50, $K$=3)',
            save_path=os.path.join(fig_base, 'coord50-5-1_K3_pareto_comparison.png'),
        )
    else:
        print("  [错误] 找不到 n=50 结果文件!")

    # ================================================================
    # 2. Prodhon n=100: 所有6个实例全部画图
    # ================================================================
    print('\n--- Prodhon n=100 (全部实例) ---')
    n100_file = find_result_file('exp_prodhon_n100_*.json')
    if n100_file:
        with open(n100_file, 'r', encoding='utf-8') as fh:
            n100_data = json.load(fh)

        N100_ALGO_ORDER = ['ACO-ALNS', 'Improved-NSGA-II', 'NSGA-II', 'SPEA2', 'MOPSO', 'MOEA/D']

        for idx, inst in enumerate(n100_data['instances']):
            name = inst.get('instance_name', f'inst_{idx}')
            # 检查是否有足够数据
            has_aco = any(len(r.get('solutions', [])) > 0 for r in inst['algorithms'].get('ACO-ALNS', []))
            if not has_aco:
                print(f"  [跳过] {name}: ACO-ALNS无solutions数据")
                continue
            plot_multi_pareto(
                json_path=n100_file,
                instance_key=name,
                instance_idx=idx,
                algo_order=N100_ALGO_ORDER,
                title=f'{name} ($n$=100, $K$=6)',
                save_path=os.path.join(fig_base, f'{name}_pareto_comparison.png'),
            )
    else:
        print("  [错误] 找不到 n=100 结果文件!")

    # ================================================================
    # 3. Barreto Christ75
    # ================================================================
    print('\n--- Barreto Christ75 ---')
    christ_file = find_result_file('exp_barreto*Christ75*.json')
    if christ_file:
        plot_multi_pareto(
            json_path=christ_file,
            instance_key='Christ75',
            instance_idx=0,
            algo_order=BARRETO_ALGO_ORDER,
            title='(a) Christ75 ($n$=65, $K$=4)',
            save_path=os.path.join(fig_base, 'barreto_Christ75_pareto_comparison.png'),
        )
    else:
        print("  [错误] 找不到 Christ75 结果文件!")

    # ================================================================
    # 4. Barreto Or117
    # ================================================================
    print('\n--- Barreto Or117 ---')
    or117_file = find_result_file('exp_barreto*Or117*.json')
    if or117_file:
        plot_multi_pareto(
            json_path=or117_file,
            instance_key='Or117',
            instance_idx=0,
            algo_order=BARRETO_ALGO_ORDER,
            title='(b) Or117 ($n$=103, $K$=6)',
            save_path=os.path.join(fig_base, 'barreto_Or117_pareto_comparison.png'),
        )
    else:
        print("  [错误] 找不到 Or117 结果文件!")

    print('\n' + '=' * 60)
    print('  全部完成! 输出目录:', fig_base)
    print('=' * 60)


if __name__ == '__main__':
    main()

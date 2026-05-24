#!/usr/bin/env python3
"""生成论文5.9节收敛曲线图 — 学术风格

生成3张图（每张含f1+f2双轴或独立图）：
1. Prodhon n=50 coord50-5-1 代表性实例
2. Prodhon n=100 coord100-10-1 代表性实例
3. Prodhon n=20 coord20-5-2 代表性实例

学术规范：
- 5 seed均值 + 标准差带状图
- 统一颜色方案
- SimHei字体、300 DPI、刻度朝内
- 坐标轴/图例均中文
"""

import json
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from typing import Dict, List, Optional, Tuple

from utils.result_visualizer import FONT_SIZES, ALGO_COLORS, ALGO_MARKERS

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

ALGO_ORDER = ['ACO-ALNS', 'Improved-NSGA-II', 'NSGA-II', 'SPEA2', 'MOPSO', 'MOEA/D']

ALGO_LABELS = {
    'ACO-ALNS': 'ACO-ALNS',
    'Improved-NSGA-II': '改进NSGA-II',
    'NSGA-II': 'NSGA-II',
    'SPEA2': 'SPEA2',
    'MOPSO': 'MOPSO',
    'MOEA/D': 'MOEA/D',
}


def extract_convergence_data(json_path: str, instance_idx: int = 0):
    """从JSON中提取指定实例的收敛数据
    
    gen_log: [gen, elapsed, n_pareto, hv, best_f1, best_f2]
    
    Returns:
        Dict[algo_name, List[{'times':[], 'f1s':[], 'f2s':[], 'hvs':[]}]]
        每个algo一个list，包含5个run的数据
    """
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    inst = data['instances'][instance_idx]
    result = {}
    
    for algo_name, runs in inst['algorithms'].items():
        algo_data = []
        for run in runs:
            gl = run.get('gen_log', [])
            if not gl:
                continue
            times = [g[1] for g in gl]
            raw_f1 = [g[4] for g in gl]
            raw_f2 = [g[5] for g in gl]
            raw_hv = [g[3] for g in gl]
            
            # 累积最优（f1/f2取min, hv取max）
            best_f1, best_f2, best_hv = [], [], []
            bf1, bf2, bhv = np.inf, np.inf, -np.inf
            for f1, f2, hv in zip(raw_f1, raw_f2, raw_hv):
                bf1, bf2, bhv = min(bf1, f1), min(bf2, f2), max(bhv, hv)
                best_f1.append(bf1)
                best_f2.append(bf2)
                best_hv.append(bhv)
            
            algo_data.append({
                'times': times,
                'f1s': best_f1,
                'f2s': best_f2,
                'hvs': best_hv,
            })
        result[algo_name] = algo_data
    
    return result


def interpolate_runs(runs: List[dict], key: str, n_grid: int = 150,
                     time_limit: float = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """将多个run的收敛数据插值到统一时间网格
    
    Args:
        runs: List of {'times':[], 'f1s':[], 'f2s':[], 'hvs':[]}
        key: 'f1s', 'f2s', 'hvs'
        n_grid: 插值点数
        time_limit: 时间上限
    
    Returns:
        (t_grid, mean_vals, std_vals)
    """
    if not runs:
        return np.array([]), np.array([]), np.array([])
    
    if time_limit is None:
        time_limit = max(r['times'][-1] for r in runs if r['times'])
    
    t_grid = np.linspace(0, time_limit, n_grid)
    interpolated = []
    
    for r in runs:
        t_arr = np.array(r['times'])
        v_arr = np.array(r[key])
        if len(t_arr) < 2:
            continue
        interp_v = np.interp(t_grid, t_arr, v_arr)
        # 超出范围的用最后值填充
        mask_after = t_grid > t_arr[-1]
        if mask_after.any():
            interp_v[mask_after] = v_arr[-1]
        interpolated.append(interp_v)
    
    if not interpolated:
        return t_grid, np.full_like(t_grid, np.nan), np.full_like(t_grid, np.nan)
    
    interpolated = np.array(interpolated)
    return t_grid, np.nanmean(interpolated, axis=0), np.nanstd(interpolated, axis=0)


def plot_dual_convergence(
    json_path: str,
    instance_idx: int = 0,
    title_suffix: str = '',
    time_limit: float = None,
    n_grid: int = 150,
    save_prefix: str = None,
    figsize: Tuple[float, float] = (9, 6),
    algos_to_plot: List[str] = None,
):
    """绘制f1和f2的双图收敛曲线（论文5.9主图）
    
    生成2张独立图：
    - {save_prefix}_f1.png: 总飞行距离收敛
    - {save_prefix}_f2.png: 完成时间收敛
    """
    data = extract_convergence_data(json_path, instance_idx)
    
    if algos_to_plot is None:
        algos_to_plot = [a for a in ALGO_ORDER if a in data]
    
    if not time_limit:
        max_t = 0
        for algo in algos_to_plot:
            for r in data.get(algo, []):
                if r['times']:
                    max_t = max(max_t, r['times'][-1])
        time_limit = max_t * 1.02
    
    for key, ylabel, filename_suffix in [
        ('f1s', '最优总飞行距离 $f_1$ (km)', 'f1'),
        ('f2s', '最优巡检完成时间 $f_2$ (min)', 'f2'),
    ]:
        fig, ax = plt.subplots(figsize=figsize)
        
        for algo_name in algos_to_plot:
            runs = data.get(algo_name, [])
            if not runs:
                continue
            
            t_grid, mean_vals, std_vals = interpolate_runs(
                runs, key, n_grid=n_grid, time_limit=time_limit
            )
            
            if len(t_grid) == 0:
                continue
            
            # 单位转换
            if key == 'f1s':
                mean_vals = mean_vals / 1000  # m -> km
                std_vals = std_vals / 1000
            
            color = ALGO_COLORS.get(algo_name, '#888888')
            label = ALGO_LABELS.get(algo_name, algo_name)
            lw = 2.5 if algo_name == 'ACO-ALNS' else 1.5
            zorder = 10 if algo_name == 'ACO-ALNS' else 5
            
            # 标准差带
            if len(runs) > 1:
                ax.fill_between(t_grid, mean_vals - std_vals, mean_vals + std_vals,
                              color=color, alpha=0.10, zorder=zorder - 1)
            
            # 均值曲线
            ax.plot(t_grid, mean_vals, color=color, linewidth=lw,
                   label=label, zorder=zorder)
        
        ax.set_xlabel('计算时间 (s)', fontsize=FONT_SIZES['label'])
        ax.set_ylabel(ylabel, fontsize=FONT_SIZES['label'])
        
        if title_suffix:
            ax.set_title(f'{title_suffix}', fontsize=FONT_SIZES['title'], fontweight='bold')
        
        ax.legend(fontsize=FONT_SIZES['legend'] - 2, loc='best', ncol=1 if len(algos_to_plot) <= 4 else 2)
        ax.grid(True, alpha=0.25, linestyle='--', linewidth=0.5)
        ax.set_xlim(0, time_limit)
        ax.tick_params(axis='both', which='major', labelsize=FONT_SIZES['tick'])
        
        plt.tight_layout()
        
        if save_prefix:
            os.makedirs(os.path.dirname(save_prefix) or '.', exist_ok=True)
            sp = f'{save_prefix}_{filename_suffix}.png'
            plt.savefig(sp, dpi=300, bbox_inches='tight',
                       facecolor='white', edgecolor='none')
            print(f"[保存] 收敛曲线: {sp}")
        plt.close()


def plot_combined_convergence(
    json_path: str,
    instance_idx: int = 0,
    title_suffix: str = '',
    time_limit: float = None,
    n_grid: int = 150,
    save_path: str = None,
    figsize: Tuple[float, float] = (14, 6),
    algos_to_plot: List[str] = None,
):
    """绘制f1和f2的双子图收敛曲线（并排）"""
    data = extract_convergence_data(json_path, instance_idx)
    
    if algos_to_plot is None:
        algos_to_plot = [a for a in ALGO_ORDER if a in data]
    
    if not time_limit:
        max_t = 0
        for algo in algos_to_plot:
            for r in data.get(algo, []):
                if r['times']:
                    max_t = max(max_t, r['times'][-1])
        time_limit = max_t * 1.02
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    
    for key, ax, ylabel in [
        ('f1s', ax1, '最优总飞行距离 $f_1$ (km)'),
        ('f2s', ax2, '最优巡检完成时间 $f_2$ (min)'),
    ]:
        for algo_name in algos_to_plot:
            runs = data.get(algo_name, [])
            if not runs:
                continue
            
            t_grid, mean_vals, std_vals = interpolate_runs(
                runs, key, n_grid=n_grid, time_limit=time_limit
            )
            
            if len(t_grid) == 0:
                continue
            
            if key == 'f1s':
                mean_vals = mean_vals / 1000
                std_vals = std_vals / 1000
            
            color = ALGO_COLORS.get(algo_name, '#888888')
            label = ALGO_LABELS.get(algo_name, algo_name)
            lw = 2.5 if algo_name == 'ACO-ALNS' else 1.5
            zorder = 10 if algo_name == 'ACO-ALNS' else 5
            
            if len(runs) > 1:
                ax.fill_between(t_grid, mean_vals - std_vals, mean_vals + std_vals,
                              color=color, alpha=0.10, zorder=zorder - 1)
            
            ax.plot(t_grid, mean_vals, color=color, linewidth=lw,
                   label=label, zorder=zorder)
        
        ax.set_xlabel('计算时间 (s)', fontsize=FONT_SIZES['label'])
        ax.set_ylabel(ylabel, fontsize=FONT_SIZES['label'])
        ax.legend(fontsize=FONT_SIZES['legend_small'] - 2, loc='upper right', framealpha=0.95,
                  ncol=2, columnspacing=1.0, handlelength=1.5, handletextpad=0.4, borderpad=0.4)
        ax.grid(True, alpha=0.25, linestyle='--', linewidth=0.5)
        ax.set_xlim(0, time_limit)
        
        # 修复: 强制y轴覆盖所有算法的数据范围（防止某些算法的线被挤出视图）
        ax.relim()
        ax.autoscale_view(scaley=True)
        ax.tick_params(axis='both', which='major', labelsize=FONT_SIZES['tick'])
    
    ax1.set_title('(a) 总飞行距离收敛', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax2.set_title('(b) 巡检完成时间收敛', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    
    if title_suffix:
        fig.suptitle(title_suffix, fontsize=FONT_SIZES['title'], fontweight='bold', y=1.02)
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight',
                   facecolor='white', edgecolor='none')
        print(f"[保存] 双子图收敛: {save_path}")
    plt.close()


def plot_hv_convergence(
    json_path: str,
    instance_idx: int = 0,
    title_suffix: str = '',
    time_limit: float = None,
    n_grid: int = 150,
    save_path: str = None,
    figsize: Tuple[float, float] = (9, 6),
    algos_to_plot: List[str] = None,
):
    """绘制HV收敛曲线（单图）—— 需要修复_compute_hv_local Bug后重跑实验的数据"""
    data = extract_convergence_data(json_path, instance_idx)
    
    if algos_to_plot is None:
        algos_to_plot = [a for a in ALGO_ORDER if a in data]
    
    if not time_limit:
        max_t = 0
        for algo in algos_to_plot:
            for r in data.get(algo, []):
                if r['times']:
                    max_t = max(max_t, r['times'][-1])
        time_limit = max_t * 1.02
    
    fig, ax = plt.subplots(1, 1, figsize=figsize)
    
    for algo_name in algos_to_plot:
        runs = data.get(algo_name, [])
        if not runs:
            continue
        
        t_grid, mean_vals, std_vals = interpolate_runs(
            runs, 'hvs', n_grid=n_grid, time_limit=time_limit
        )
        
        if len(t_grid) == 0:
            continue
        
        # HV单位: 1e6
        mean_vals = mean_vals / 1e6
        std_vals = std_vals / 1e6
        
        color = ALGO_COLORS.get(algo_name, '#888888')
        label = ALGO_LABELS.get(algo_name, algo_name)
        lw = 2.5 if algo_name == 'ACO-ALNS' else 1.5
        zorder = 10 if algo_name == 'ACO-ALNS' else 5
        
        if len(runs) > 1:
            ax.fill_between(t_grid, mean_vals - std_vals, mean_vals + std_vals,
                          color=color, alpha=0.10, zorder=zorder - 1)
        
        ax.plot(t_grid, mean_vals, color=color, linewidth=lw,
               label=label, zorder=zorder)
    
    ax.set_xlabel('计算时间 (s)', fontsize=FONT_SIZES['label'])
    ax.set_ylabel('超体积指标 HV ($\\times 10^6$)', fontsize=FONT_SIZES['label'])
    
    if title_suffix:
        ax.set_title(f'{title_suffix}', fontsize=FONT_SIZES['title'], fontweight='bold')
    
    ax.legend(fontsize=FONT_SIZES['legend'], loc='best')
    ax.grid(True, alpha=0.25, linestyle='--', linewidth=0.5)
    ax.set_xlim(0, time_limit)
    ax.tick_params(axis='both', which='major', labelsize=FONT_SIZES['tick'])
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight',
                   facecolor='white', edgecolor='none')
        print(f"[保存] HV收敛曲线: {save_path}")
    plt.close()


def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    project_root = os.path.dirname(base_dir)
    results_dir = os.path.join(base_dir, 'results')
    fig_dir = os.path.join(project_root, 'thesis_figures', 'convergence')
    os.makedirs(fig_dir, exist_ok=True)
    
    if sys.platform == 'win32':
        try:
            sys.stdout.reconfigure(encoding='utf-8')
            sys.stderr.reconfigure(encoding='utf-8')
        except Exception:
            pass
    
    # ====== 新跑的4实例数据（2026-04-12/13，6算法，HV统一） ======
    new_results = {
        'n20': {
            'file': os.path.join(results_dir, 'exp_prodhon_n20_20260412_220557.json'),
            'title': 'Prodhon coord20-5-2 ($n$=20, $K$=2)',
            'time_limit': 62,
            'prefix': 'convergence_prodhon_n20',
        },
        'n50': {
            'file': os.path.join(results_dir, 'exp_prodhon_n50_20260412_230134.json'),
            'title': 'Prodhon coord50-5-1 ($n$=50, $K$=3)',
            'time_limit': 122,
            'prefix': 'convergence_prodhon_n50',
        },
        'n100': {
            'file': os.path.join(results_dir, 'exp_prodhon_n100_20260413_000118.json'),
            'title': 'Prodhon coord100-10-1 ($n$=100, $K$=6)',
            'time_limit': 122,
            'prefix': 'convergence_prodhon_n100',
        },
        'Das88': {
            'file': os.path.join(results_dir, 'exp_barreto_coordDas88_20260413_005906.json'),
            'title': 'Barreto Das88 ($n$=80, $K$=4)',
            'time_limit': 122,
            'prefix': 'convergence_barreto_das88',
        },
    }
    
    # 6算法对比（不含MO-ACO）
    six_algos = ['ACO-ALNS', 'Improved-NSGA-II', 'NSGA-II', 'SPEA2', 'MOPSO', 'MOEA/D']

    for key, cfg in new_results.items():
        fpath = cfg['file']
        if not os.path.exists(fpath):
            print(f"[跳过] 文件不存在: {fpath}")
            continue
        
        print(f"\n===== {key}: {cfg['title']} =====")
        
        # f1/f2 双子图收敛
        plot_combined_convergence(
            json_path=fpath,
            instance_idx=0,
            title_suffix=cfg['title'],
            time_limit=cfg['time_limit'],
            save_path=os.path.join(fig_dir, f'{cfg["prefix"]}.png'),
            algos_to_plot=six_algos,
        )
        
        # HV 收敛曲线（6算法对比）
        plot_hv_convergence(
            json_path=fpath,
            instance_idx=0,
            title_suffix=cfg['title'] + ' HV收敛',
            time_limit=cfg['time_limit'],
            save_path=os.path.join(fig_dir, f'convergence_hv_{key}.png'),
            algos_to_plot=six_algos,
        )

    print("\n===== 全部收敛曲线图生成完成 =====")
    print(f"保存目录: {os.path.abspath(fig_dir)}")


if __name__ == '__main__':
    main()

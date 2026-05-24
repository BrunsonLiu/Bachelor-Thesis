"""
实验结果可视化模块 — 从 JSON 结果文件直接绘图
=============================================

与 utils/visualization.py 不同，本模块直接从已保存的 JSON 结果文件读取数据，
无需重新运行算法或构建 LRPSolution 对象。

核心流程：
  1. 加载 JSON → 提取 solutions/routes/open_airports
  2. 根据 dataset_source + instance_name 重建 LRPProblem（仅获取坐标）
  3. 绘制路径图、Pareto前沿对比图等

论文规范：
  - 所有图片标题、轴标签均为中文
  - 每张图独立保存（不使用子图布局）
  - 字体：SimHei / Microsoft YaHei
  - DPI: 300

用法：
  from utils.result_visualizer import ResultVisualizer

  viz = ResultVisualizer('results/experiment_20260330_194151.json')
  viz.plot_route_single()            # 单算法路径图（每算法一张）
  viz.plot_pareto_comparison()       # 多算法 Pareto 前沿对比
  viz.plot_convergence_f1()          # 收敛曲线-距离（独立图）
  viz.plot_convergence_f2()          # 收敛曲线-C_max（独立图）
  viz.plot_convergence_hv()          # 收敛曲线-HV（独立图）
  viz.plot_instance_summary()        # 算法性能对比柱状图
  viz.plot_all(save_dir='../thesis_figures/')"""

import json
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from typing import Dict, List, Optional, Tuple

# 项目根目录（thesis_code 的上级目录）
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
_DEFAULT_FIG_DIR = os.path.join(os.path.dirname(_PROJECT_ROOT), 'thesis_figures')

# 设置中文字体（武汉大学本科毕业论文规范）
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 17
plt.rcParams['legend.framealpha'] = 0.9
plt.rcParams['legend.edgecolor'] = '0.7'
plt.rcParams['axes.linewidth'] = 1.0
plt.rcParams['xtick.direction'] = 'in'
plt.rcParams['ytick.direction'] = 'in'

# ============================================================
# 统一字号标准（所有图表共享，唯一来源）
# ============================================================
FONT_SIZES = {
    'base': 22,         # 基础字号（rcParams['font.size']）
    'title': 24,        # 图标题
    'subtitle': 22,     # 子图标题
    'label': 22,        # 轴标签 xlabel/ylabel
    'tick': 20,         # 刻度标签
    'legend': 19,       # 图例
    'legend_small': 18, # 图例（紧凑布局用）
    'annotate': 19,     # 标注文字
    'inset_label': 20,  # inset子图轴标签
    'inset_tick': 18,   # inset子图刻度
    'inset_title': 21,  # inset子图标题
}

# ============================================================
# 统一颜色方案（所有图表共享）
# ============================================================
ALGO_COLORS = {
    'ACO-ALNS': '#d62728',       # 红色 — 主算法突出
    'MO-ACO-ALNS': '#d62728',    # 红色 — 消融实验用
    'ACO': '#1f77b4',
    'MO-ACO': '#1f77b4',         # 蓝色 — 消融实验用
    'NSGA-II': '#2ca02c',
    'MOEA/D': '#ff7f0e',
    'MOPSO': '#9467bd',
    'SPEA2': '#8c564b',
    'Improved-NSGA-II': '#e377c2',
    'D3-CT_k': '#17becf',
    'D10-Pareto': '#bcbd22',
    'D3+D10': '#7f7f7f',
}
DEFAULT_COLORS = ['#1f77b4', '#d62728', '#2ca02c', '#ff7f0e', '#9467bd',
                  '#8c564b', '#e377c2', '#17becf', '#bcbd22', '#7f7f7f']
ALGO_MARKERS = ['o', 's', '^', 'D', 'v', 'p', 'h', '*', 'X', 'P']


def _get_algo_color(algo_name: str, idx: int = 0) -> str:
    return ALGO_COLORS.get(algo_name, DEFAULT_COLORS[idx % len(DEFAULT_COLORS)])


def _get_algo_marker(idx: int = 0) -> str:
    return ALGO_MARKERS[idx % len(ALGO_MARKERS)]


def _get_algo_linewidth(algo_name: str) -> float:
    """主算法线条加粗"""
    return 2.5 if algo_name == 'ACO-ALNS' else 1.5


# ============================================================
# 问题重建 — 从 JSON 元信息恢复坐标
# ============================================================

def _rebuild_problem(dataset_source: str, instance_name: str) -> 'LRPProblem':
    """根据 dataset_source 和 instance_name 重建 LRPProblem（仅用于获取坐标）

    Args:
        dataset_source: 'prodhon' / 'changzhou' / 'barreto'
        instance_name: 实例名

    Returns:
        LRPProblem 实例
    """
    if dataset_source == 'prodhon':
        from utils.prodhon_loader import list_prodhon_instances, load_prodhon_instance
        n_str = instance_name.split('_n')[1].split('_')[0] if '_n' in instance_name else '50'
        sizes = [int(n_str)]
        instances = list_prodhon_instances(sizes=sizes)
        if not instances:
            raise RuntimeError(f"找不到 Prodhon coord{n_str} 实例")
        filepath = instances[0][0]
        return load_prodhon_instance(filepath)

    elif dataset_source == 'changzhou':
        from utils.real_data_loader import build_lrp_from_n
        import re
        match = re.search(r'_n(\d+)', instance_name)
        if match:
            n = int(match.group(1))
        else:
            raise ValueError(f"无法从实例名 '{instance_name}' 推断常州数据规模")
        return build_lrp_from_n(n)

    elif dataset_source == 'barreto':
        from utils.barreto_loader import load_barreto_instance, BARRETO_DIR
        # 实例名如 'Christ75_K4' -> 在 BARRETO_DIR 下搜索
        for fname in os.listdir(BARRETO_DIR):
            if fname.endswith('.dat') and instance_name.split('_')[0] in fname:
                return load_barrito_instance(os.path.join(BARRETO_DIR, fname))
        raise RuntimeError(f"找不到 Barreto 实例: {instance_name}")

    else:
        raise ValueError(f"未知数据集: {dataset_source}")


# ============================================================
# ResultVisualizer — 主类
# ============================================================

class ResultVisualizer:
    """实验结果可视化器

    从 JSON 文件加载实验结果，绘制路径图、Pareto 前沿、收敛曲线等。
    所有图表遵循论文规范：中文标题、中文轴标签、独立图片。
    """

    def __init__(self, json_path: str):
        if not os.path.exists(json_path):
            raise FileNotFoundError(f"结果文件不存在: {json_path}")

        with open(json_path, 'r', encoding='utf-8') as f:
            self.data = json.load(f)

        self.json_path = os.path.abspath(json_path)
        self.timestamp = self.data.get('timestamp', 'unknown')

        # 缓存已加载的问题实例
        self._problem_cache: Dict[str, object] = {}

        print(f"[ResultVisualizer] 加载结果: {json_path}")
        print(f"  时间戳: {self.timestamp}")
        print(f"  模型: {self.data.get('model', 'N/A')}")
        print(f"  实例数: {len(self.data.get('instances', []))}")

    # ----------------------------------------------------------
    # 数据提取
    # ----------------------------------------------------------

    def get_instance(self, idx: int = 0) -> dict:
        return self.data['instances'][idx]

    def get_algorithms(self, instance: dict) -> List[str]:
        return list(instance['algorithms'].keys())

    def get_best_solution(self, instance: dict, algo_name: str,
                          run_idx: int = 0, criterion: str = 'f1') -> Optional[dict]:
        runs = instance['algorithms'].get(algo_name, [])
        if not runs or run_idx >= len(runs):
            return None
        solutions = runs[run_idx].get('solutions', [])
        if not solutions:
            return None
        if criterion == 'f1':
            return min(solutions, key=lambda s: s['f1'])
        elif criterion == 'f2':
            return min(solutions, key=lambda s: s['f2'])
        return solutions[0]

    def get_pareto_solutions(self, instance: dict, algo_name: str,
                             run_idx: int = 0) -> List[dict]:
        runs = instance['algorithms'].get(algo_name, [])
        if not runs or run_idx >= len(runs):
            return []
        return runs[run_idx].get('solutions', [])

    def get_problem(self, instance: dict):
        key = instance['instance_name']
        if key not in self._problem_cache:
            self._problem_cache[key] = _rebuild_problem(
                instance['dataset_source'],
                instance['instance_name']
            )
        return self._problem_cache[key]

    # ----------------------------------------------------------
    # 路径图 — 每个算法单独一张图
    # ----------------------------------------------------------

    def plot_route_single(
        self,
        instance_idx: int = 0,
        run_idx: int = 0,
        criterion: str = 'f1',
        save_dir: str = None,
        figsize: Tuple[int, int] = (10, 8),
    ):
        """单算法路径图 — 每个算法生成一张独立图片

        Args:
            instance_idx: 实例索引
            run_idx: 运行索引
            criterion: 选解标准 ('f1' 或 'f2')
            save_dir: 保存目录（自动按算法命名）
            figsize: 图片尺寸
        """
        import matplotlib.lines as mlines

        instance = self.get_instance(instance_idx)
        algos = self.get_algorithms(instance)
        problem = self.get_problem(instance)

        if not algos:
            print("没有算法数据可绘制")
            return

        colors = plt.cm.tab10.colors

        # 计算统一坐标范围
        all_x = [tp.x for tp in problem.task_points] + [a.x for a in problem.candidate_airports]
        all_y = [tp.y for tp in problem.task_points] + [a.y for a in problem.candidate_airports]
        margin_x = (max(all_x) - min(all_x)) * 0.08 + 200
        margin_y = (max(all_y) - min(all_y)) * 0.08 + 200
        xlim = (min(all_x) - margin_x, max(all_x) + margin_x)
        ylim = (min(all_y) - margin_y, max(all_y) + margin_y)

        saved_paths = []

        for algo_name in algos:
            sol = self.get_best_solution(instance, algo_name, run_idx, criterion)
            if sol is None:
                print(f"  {algo_name}: 无解，跳过")
                continue

            fig, ax = plt.subplots(figsize=figsize)
            open_airports = set(sol['open_airports'])
            routes = sol['routes']

            # 绘制候选机场（未开启）
            for airport in problem.candidate_airports:
                if airport.id not in open_airports:
                    ax.scatter(airport.x, airport.y, c='lightgray', s=50, marker='s',
                              zorder=4, edgecolors='gray', linewidths=0.5, alpha=0.4)

            # 绘制巡检点（小而清晰，用空心圆圈避免密集重叠）
            task_x = [tp.x for tp in problem.task_points]
            task_y = [tp.y for tp in problem.task_points]
            ax.scatter(task_x, task_y, c='white', s=20, marker='o',
                      zorder=3, edgecolors='steelblue', linewidths=0.6, alpha=0.9)

            # 绘制路径（按机场着色）
            color_idx = 0
            route_legend_handles = []
            for airport_id in sorted(open_airports):
                ap_str = str(airport_id)
                if ap_str not in routes:
                    continue

                color = colors[color_idx % len(colors)]
                ap_coords = problem.get_airport_coords(airport_id)

                # 绘制开启机场（缩小，用五角星区分于候选）
                ax.scatter(ap_coords[0], ap_coords[1], c='red', s=120, marker='*',
                          zorder=5, edgecolors='darkred', linewidths=1.0)

                has_route = False
                for trip in routes[ap_str]:
                    if not trip:
                        continue
                    has_route = True
                    xs = [ap_coords[0]]
                    ys = [ap_coords[1]]
                    for task_id in trip:
                        tx, ty = problem.get_task_coords(task_id)
                        xs.append(tx)
                        ys.append(ty)
                    xs.append(ap_coords[0])
                    ys.append(ap_coords[1])
                    ax.plot(xs, ys, c=color, linewidth=1.2, alpha=0.5, zorder=2)

                if has_route:
                    handle, = ax.plot([], [], c=color, linewidth=2, label=f'机场{airport_id}')
                    route_legend_handles.append(handle)
                color_idx += 1

            # 信息框
            info = (f"$f_1$ = {sol['f1']/1000:.2f} km\n"
                   f"$f_2$ = {sol['f2']:.1f} min\n"
                   f"开启机场: {sorted(open_airports)}\n"
                   f"架次: {sol['n_trips']}")
            ax.text(0.02, 0.98, info, transform=ax.transAxes,
                   fontsize=FONT_SIZES['annotate'], verticalalignment='top',
                   bbox=dict(boxstyle='round,pad=0.4', facecolor='lightyellow', alpha=0.9))

            # 图例
            legend_handles = [
                mlines.Line2D([], [], color='steelblue', marker='o', linestyle='None',
                              markersize=4, markeredgecolor='steelblue', markerfacecolor='white', label='巡检点'),
                mlines.Line2D([], [], color='red', marker='*', linestyle='None',
                              markersize=8, markeredgecolor='darkred', label='开启机场'),
                mlines.Line2D([], [], color='lightgray', marker='s', linestyle='None',
                              markersize=4, markeredgecolor='gray', alpha=0.5, label='候选机场'),
            ]
            legend_handles.extend(route_legend_handles)
            ax.legend(handles=legend_handles, fontsize=FONT_SIZES['legend_small'], loc='lower left', ncol=2, framealpha=0.8)

            ax.set_xlim(xlim)
            ax.set_ylim(ylim)
            ax.set_xlabel('X 坐标 (m)', fontsize=FONT_SIZES['label'])
            ax.set_ylabel('Y 坐标 (m)', fontsize=FONT_SIZES['label'])
            criterion_label = '距离最优' if criterion == 'f1' else '时间最优'
            ax.set_title(f'{algo_name} 无人机巡检路径规划\n（{instance["instance_name"]}，{criterion_label}解）',
                        fontsize=FONT_SIZES['title'], fontweight='bold')
            ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
            ax.set_aspect('equal', adjustable='datalim')
            plt.tight_layout()

            if save_dir:
                os.makedirs(save_dir, exist_ok=True)
                fname = f'{instance["instance_name"]}_{algo_name}_route.png'
                sp = os.path.join(save_dir, fname)
                plt.savefig(sp, dpi=300, bbox_inches='tight')
                saved_paths.append(sp)
                print(f"[保存] 路径图: {sp}")
            plt.close()

        return saved_paths

    # ----------------------------------------------------------
    # Pareto 前沿对比图（多算法同图，已是独立图）
    # ----------------------------------------------------------

    def plot_pareto_comparison(
        self,
        instance_idx: int = 0,
        run_idx: int = 0,
        save_path: str = None,
        figsize: Tuple[int, int] = (10, 7),
    ):
        """多算法 Pareto 前沿对比图

        Args:
            instance_idx: 实例索引
            run_idx: 运行索引
            save_path: 保存路径
            figsize: 图片尺寸
        """
        instance = self.get_instance(instance_idx)
        algos = self.get_algorithms(instance)

        if not algos:
            print("没有算法数据可绘制")
            return

        fig, ax = plt.subplots(figsize=figsize)

        for i, algo_name in enumerate(algos):
            solutions = self.get_pareto_solutions(instance, algo_name, run_idx)
            if not solutions:
                continue

            f1s = [s['f1'] / 1000 for s in solutions]
            f2s = [s['f2'] for s in solutions]

            sorted_pairs = sorted(zip(f1s, f2s))
            f1s_sorted, f2s_sorted = zip(*sorted_pairs)

            color = _get_algo_color(algo_name, i)
            marker = _get_algo_marker(i)
            lw = _get_algo_linewidth(algo_name)

            ax.scatter(f1s_sorted, f2s_sorted, c=color, marker=marker,
                      s=120, alpha=0.8, edgecolors='black', linewidths=0.5,
                      label=algo_name, zorder=3)
            ax.plot(f1s_sorted, f2s_sorted, c=color, linewidth=lw,
                   alpha=0.5, linestyle='--', zorder=2)

            # 标注最优解
            best_f1_sol = min(solutions, key=lambda s: s['f1'])
            ax.annotate(f"({best_f1_sol['f1']/1000:.1f}, {best_f1_sol['f2']:.1f})",
                       (best_f1_sol['f1']/1000, best_f1_sol['f2']),
                       textcoords="offset points", xytext=(10, 5),
                       fontsize=FONT_SIZES['annotate'], color=color, alpha=0.9)

        ax.set_xlabel('总飞行距离 $f_1$ (km)', fontsize=FONT_SIZES['label'])
        ax.set_ylabel('巡检完成时间 $f_2$ $C_{max}$ (min)', fontsize=FONT_SIZES['label'])
        ax.set_title(f'{instance["instance_name"]} — Pareto 前沿对比', fontsize=FONT_SIZES['title'], fontweight='bold')
        ax.legend(fontsize=FONT_SIZES['legend'], loc='best')
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        plt.tight_layout()

        if save_path:
            os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"[保存] Pareto对比图: {save_path}")
        plt.close()

    # ----------------------------------------------------------
    # 收敛曲线 — 拆分为3张独立图
    # ----------------------------------------------------------

    def _get_convergence_data(self, instance, algo_name, run_idx=0):
        """提取收敛数据，返回 (x_vals, best_f1s, best_f2s, best_hvs) 或 None"""
        runs = instance['algorithms'].get(algo_name, [])
        if not runs or run_idx >= len(runs):
            return None
        gen_log = runs[run_idx].get('gen_log', [])
        if not gen_log:
            return None

        elapsed = [g[1] for g in gen_log]
        dists = [g[4] / 1000 for g in gen_log]
        cmaxs = [g[5] for g in gen_log]
        raw_hvs = [g[3] for g in gen_log]

        # 累积最优
        best_dists, best_cmaxs, best_hvs = [], [], []
        bd, bc, bh = np.inf, np.inf, -np.inf
        for d, c, h in zip(dists, cmaxs, raw_hvs):
            bd, bc, bh = min(bd, d), min(bc, c), max(bh, h)
            best_dists.append(bd)
            best_cmaxs.append(bc)
            best_hvs.append(bh)

        return elapsed, best_dists, best_cmaxs, best_hvs

    def plot_convergence_f1(
        self,
        instance_idx: int = 0,
        run_idx: int = 0,
        save_path: str = None,
        figsize: Tuple[int, int] = (9, 6),
        x_axis: str = 'time',
    ):
        """收敛曲线 — 总飞行距离 f1（独立图）"""
        instance = self.get_instance(instance_idx)
        algos = self.get_algorithms(instance)
        xlabel = '迭代次数' if x_axis == 'gen' else '计算时间 (s)'

        fig, ax = plt.subplots(figsize=figsize)

        for i, algo_name in enumerate(algos):
            data = self._get_convergence_data(instance, algo_name, run_idx)
            if data is None:
                continue
            elapsed, best_dists, _, _ = data
            x_vals = [g[0] for g in instance['algorithms'][algo_name][run_idx]['gen_log']] if x_axis == 'gen' else elapsed

            color = _get_algo_color(algo_name, i)
            lw = _get_algo_linewidth(algo_name)
            marker = 'o' if algo_name == 'ACO-ALNS' else None
            ms = 3 if marker else 0
            zorder = 5 if algo_name == 'ACO-ALNS' else 3

            ax.plot(x_vals, best_dists, c=color, linewidth=lw, label=algo_name,
                   marker=marker, markersize=ms, zorder=zorder)

        ax.set_xlabel(xlabel, fontsize=FONT_SIZES['label'])
        ax.set_ylabel('最优总飞行距离 $f_1$ (km)', fontsize=FONT_SIZES['label'])
        ax.set_title(f'{instance["instance_name"]} — 收敛曲线（总飞行距离）', fontsize=FONT_SIZES['title'], fontweight='bold')
        ax.invert_yaxis()
        ax.legend(fontsize=FONT_SIZES['legend'], loc='upper right')
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        plt.tight_layout()

        if save_path:
            os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"[保存] 收敛曲线-f1: {save_path}")
        plt.close()

    def plot_convergence_f2(
        self,
        instance_idx: int = 0,
        run_idx: int = 0,
        save_path: str = None,
        figsize: Tuple[int, int] = (9, 6),
        x_axis: str = 'time',
    ):
        """收敛曲线 — 巡检完成时间 f2（独立图）"""
        instance = self.get_instance(instance_idx)
        algos = self.get_algorithms(instance)
        xlabel = '迭代次数' if x_axis == 'gen' else '计算时间 (s)'

        fig, ax = plt.subplots(figsize=figsize)

        for i, algo_name in enumerate(algos):
            data = self._get_convergence_data(instance, algo_name, run_idx)
            if data is None:
                continue
            elapsed, _, best_cmaxs, _ = data
            x_vals = [g[0] for g in instance['algorithms'][algo_name][run_idx]['gen_log']] if x_axis == 'gen' else elapsed

            color = _get_algo_color(algo_name, i)
            lw = _get_algo_linewidth(algo_name)
            marker = 'o' if algo_name == 'ACO-ALNS' else None
            ms = 3 if marker else 0
            zorder = 5 if algo_name == 'ACO-ALNS' else 3

            ax.plot(x_vals, best_cmaxs, c=color, linewidth=lw, label=algo_name,
                   marker=marker, markersize=ms, zorder=zorder)

        ax.set_xlabel(xlabel, fontsize=FONT_SIZES['label'])
        ax.set_ylabel('最优巡检完成时间 $f_2$ $C_{max}$ (min)', fontsize=FONT_SIZES['label'])
        ax.set_title(f'{instance["instance_name"]} — 收敛曲线（巡检完成时间）', fontsize=FONT_SIZES['title'], fontweight='bold')
        ax.invert_yaxis()
        ax.legend(fontsize=FONT_SIZES['legend'], loc='upper right')
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        plt.tight_layout()

        if save_path:
            os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"[保存] 收敛曲线-f2: {save_path}")
        plt.close()

    def plot_convergence_hv(
        self,
        instance_idx: int = 0,
        run_idx: int = 0,
        save_path: str = None,
        figsize: Tuple[int, int] = (9, 6),
        x_axis: str = 'time',
    ):
        """收敛曲线 — 超体积指标 HV（独立图）"""
        instance = self.get_instance(instance_idx)
        algos = self.get_algorithms(instance)
        xlabel = '迭代次数' if x_axis == 'gen' else '计算时间 (s)'

        fig, ax = plt.subplots(figsize=figsize)

        for i, algo_name in enumerate(algos):
            data = self._get_convergence_data(instance, algo_name, run_idx)
            if data is None:
                continue
            elapsed, _, _, best_hvs = data
            x_vals = [g[0] for g in instance['algorithms'][algo_name][run_idx]['gen_log']] if x_axis == 'gen' else elapsed

            color = _get_algo_color(algo_name, i)
            lw = _get_algo_linewidth(algo_name)
            marker = 'o' if algo_name == 'ACO-ALNS' else None
            ms = 3 if marker else 0
            zorder = 5 if algo_name == 'ACO-ALNS' else 3

            ax.plot(x_vals, best_hvs, c=color, linewidth=lw, label=algo_name,
                   marker=marker, markersize=ms, zorder=zorder)

        ax.set_xlabel(xlabel, fontsize=FONT_SIZES['label'])
        ax.set_ylabel('超体积指标 HV ($\\times 10^6$)', fontsize=FONT_SIZES['label'])
        ax.set_title(f'{instance["instance_name"]} — 收敛曲线（超体积指标）', fontsize=FONT_SIZES['title'], fontweight='bold')
        ax.legend(fontsize=FONT_SIZES['legend'], loc='lower right')
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        plt.tight_layout()

        if save_path:
            os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"[保存] 收敛曲线-HV: {save_path}")
        plt.close()

    # 保留旧接口兼容（3合一图）
    def plot_convergence(self, instance_idx=0, run_idx=0, save_path=None,
                         figsize=(16, 5), x_axis='time'):
        """收敛曲线（兼容旧接口，生成3合1子图）"""
        instance = self.get_instance(instance_idx)
        algos = self.get_algorithms(instance)
        xlabel = '迭代次数' if x_axis == 'gen' else '计算时间 (s)'

        if not algos:
            print("没有算法数据可绘制")
            return

        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=figsize)

        for i, algo_name in enumerate(algos):
            data = self._get_convergence_data(instance, algo_name, run_idx)
            if data is None:
                continue
            elapsed, best_dists, best_cmaxs, best_hvs = data
            x_vals = [g[0] for g in instance['algorithms'][algo_name][run_idx]['gen_log']] if x_axis == 'gen' else elapsed

            color = _get_algo_color(algo_name, i)
            lw = _get_algo_linewidth(algo_name)

            ax1.plot(x_vals, best_dists, c=color, linewidth=lw, label=algo_name)
            ax2.plot(x_vals, best_cmaxs, c=color, linewidth=lw, label=algo_name)
            ax3.plot(x_vals, best_hvs, c=color, linewidth=lw, label=algo_name)

        ax1.set_xlabel(xlabel, fontsize=FONT_SIZES['label'])
        ax1.set_ylabel('总飞行距离 $f_1$ (km)', fontsize=FONT_SIZES['label'])
        ax1.set_title('(a) 总飞行距离收敛', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        ax1.legend(fontsize=FONT_SIZES['legend_small'], loc='lower left')
        ax1.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        ax1.invert_yaxis()

        ax2.set_xlabel(xlabel, fontsize=FONT_SIZES['label'])
        ax2.set_ylabel('巡检完成时间 $f_2$ $C_{max}$ (min)', fontsize=FONT_SIZES['label'])
        ax2.set_title('(b) 巡检完成时间收敛', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        ax2.legend(fontsize=FONT_SIZES['legend_small'], loc='lower left')
        ax2.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        ax2.invert_yaxis()

        ax3.set_xlabel(xlabel, fontsize=FONT_SIZES['label'])
        ax3.set_ylabel('超体积指标 HV ($\\times 10^6$)', fontsize=FONT_SIZES['label'])
        ax3.set_title('(c) 超体积指标收敛', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        ax3.legend(fontsize=FONT_SIZES['legend_small'], loc='lower right')
        ax3.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)

        fig.suptitle(f'{instance["instance_name"]} — 收敛曲线对比', fontsize=FONT_SIZES['title'], fontweight='bold', y=1.02)
        plt.tight_layout()

        if save_path:
            os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"[保存] 收敛曲线(3合1): {save_path}")
        plt.close()

    # ----------------------------------------------------------
    # 实例统计摘要（保留）
    # ----------------------------------------------------------

    def plot_instance_summary(self, instance_idx=0, save_path=None, figsize=(12, 6)):
        instance = self.get_instance(instance_idx)
        summary = instance.get('summary', {})
        algo_stats = summary.get('algorithms', {})

        if not algo_stats:
            print("该实例无 summary 数据，跳过。")
            return

        algos = list(algo_stats.keys())
        n = len(algos)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        x = np.arange(n)
        width = 0.35

        f1_means = [algo_stats[a]['f1_mean']/1000 if algo_stats[a].get('f1_mean') else 0 for a in algos]
        f1_stds = [algo_stats[a]['f1_std']/1000 if algo_stats[a].get('f1_std') else 0 for a in algos]
        f1_bests = [algo_stats[a]['f1_best']/1000 if algo_stats[a].get('f1_best') else 0 for a in algos]

        bars1 = ax1.bar(x - width/2, f1_means, width, yerr=f1_stds,
                        label='均值$\\pm$标准差', color='steelblue', alpha=0.7, capsize=5)
        ax1.bar(x + width/2, f1_bests, width, label='最佳', color='navy', alpha=0.7)
        ax1.set_xticks(x)
        ax1.set_xticklabels(algos, fontsize=FONT_SIZES['tick'], rotation=15, ha='right')
        ax1.set_ylabel('总飞行距离 $f_1$ (km)', fontsize=FONT_SIZES['label'])
        ax1.set_title('(a) 总飞行距离', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        ax1.legend(fontsize=FONT_SIZES['legend'])
        ax1.grid(True, alpha=0.3, axis='y', linestyle='--', linewidth=0.5)

        f2_means = [algo_stats[a].get('f2_mean', 0) or 0 for a in algos]
        f2_stds = [algo_stats[a].get('f2_std', 0) or 0 for a in algos]
        f2_bests = [algo_stats[a].get('f2_best', 0) or 0 for a in algos]

        bars2 = ax2.bar(x - width/2, f2_means, width, yerr=f2_stds,
                        label='均值$\\pm$标准差', color='salmon', alpha=0.7, capsize=5)
        ax2.bar(x + width/2, f2_bests, width, label='最佳', color='darkred', alpha=0.7)
        ax2.set_xticks(x)
        ax2.set_xticklabels(algos, fontsize=FONT_SIZES['tick'], rotation=15, ha='right')
        ax2.set_ylabel('巡检完成时间 $f_2$ $C_{max}$ (min)', fontsize=FONT_SIZES['label'])
        ax2.set_title('(b) 巡检完成时间', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        ax2.legend(fontsize=FONT_SIZES['legend'])
        ax2.grid(True, alpha=0.3, axis='y', linestyle='--', linewidth=0.5)

        fig.suptitle(f'{instance["instance_name"]} — 算法性能对比', fontsize=FONT_SIZES['title'], fontweight='bold', y=1.02)
        plt.tight_layout()

        if save_path:
            os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"[保存] 统计摘要图: {save_path}")
        plt.close()

    # ----------------------------------------------------------
    # 机场选择对比图（保留）
    # ----------------------------------------------------------

    def plot_airport_selection(self, instance_idx=0, run_idx=0, criterion='f1',
                               save_path=None, figsize=(10, 8)):
        instance = self.get_instance(instance_idx)
        algos = self.get_algorithms(instance)
        problem = self.get_problem(instance)

        fig, ax = plt.subplots(figsize=figsize)

        for ap in problem.candidate_airports:
            ax.scatter(ap.x, ap.y, c='lightgray', s=250, marker='s',
                      zorder=3, edgecolors='gray', linewidths=1, alpha=0.6)
            ax.annotate(f'A{ap.id}', (ap.x, ap.y), xytext=(8, 8),
                       textcoords='offset points', fontsize=FONT_SIZES['annotate'], color='gray')

        task_x = [tp.x for tp in problem.task_points]
        task_y = [tp.y for tp in problem.task_points]
        ax.scatter(task_x, task_y, c='lightblue', s=30, marker='o', zorder=2, alpha=0.5)

        algo_colors = ['#e41a1c', '#377eb8', '#4daf4a', '#984ea3', '#ff7f00']
        markers_list = ['*', 'P', 'X', 'D', 'v']

        for i, algo_name in enumerate(algos):
            sol = self.get_best_solution(instance, algo_name, run_idx, criterion)
            if sol is None:
                continue
            open_ap = sol['open_airports']
            color = algo_colors[i % len(algo_colors)]
            marker = markers_list[i % len(markers_list)]
            for ap_id in open_ap:
                ac = problem.get_airport_coords(ap_id)
                ax.scatter(ac[0], ac[1], c=color, s=400, marker=marker,
                          zorder=5, edgecolors='black', linewidths=1.5)
            short_name = algo_name.replace('ACO-ALNS', 'ACO').replace('Improved-', 'Imp-')
            ax.annotate(f'{short_name}: {sorted(open_ap)}', xy=(0.02, 0.98 - i * 0.06),
                       xycoords='axes fraction', fontsize=FONT_SIZES['annotate'], color=color, fontweight='bold',
                       bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8, edgecolor=color))

        ax.set_xlabel('X 坐标 (m)', fontsize=FONT_SIZES['label'])
        ax.set_ylabel('Y 坐标 (m)', fontsize=FONT_SIZES['label'])
        ax.set_title(f'{instance["instance_name"]} — 机场选择对比', fontsize=FONT_SIZES['title'], fontweight='bold')
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        plt.tight_layout()

        if save_path:
            os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"[保存] 机场选择图: {save_path}")
        plt.close()

    # ----------------------------------------------------------
    # 数据分布图 — Prodhon（保留）+ 常州（加地图底图）+ Barreto
    # ----------------------------------------------------------

    @staticmethod
    def plot_data_distribution(
        save_dir: str = None,
        figsize: Tuple[int, int] = (9, 7.5),
    ):
        """绘制所有数据集的分布图

        生成独立图片:
          - data_distribution_prodhon_n20.png
          - data_distribution_prodhon_n50.png
          - data_distribution_prodhon_n100.png
          - data_distribution_changzhou_n100.png （含经纬度底图）
        """
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)

        # --- Prodhon 数据集（3个规模各一张） ---
        from utils.prodhon_loader import load_prodhon_instance, PRODHON_DIR
        for n_val, fname in [(20, 'coord20-5-1.dat'), (100, 'coord100-10-1.dat')]:
            prob = load_prodhon_instance(os.path.join(PRODHON_DIR, fname))
            fig, ax = plt.subplots(figsize=figsize)
            tx = [tp.x for tp in prob.task_points]
            ty = [tp.y for tp in prob.task_points]
            ax_p = [ap.x for ap in prob.candidate_airports]
            ay_p = [ap.y for ap in prob.candidate_airports]
            ax.scatter(tx, ty, c='steelblue', s=60, zorder=2, alpha=0.8, label='巡检点')
            ax.scatter(ax_p, ay_p, c='red', s=200, marker='s', zorder=3,
                      edgecolors='black', linewidths=1.5, label='候选机场', alpha=0.6)
            ax.set_title(f'Prodhon基准数据集 ($n$={n_val})', fontsize=FONT_SIZES['title'], fontweight='bold')
            ax.set_xlabel('X 坐标 (m)', fontsize=FONT_SIZES['label'])
            ax.set_ylabel('Y 坐标 (m)', fontsize=FONT_SIZES['label'])
            ax.legend(fontsize=FONT_SIZES['legend'], loc='upper right', markerscale=1.2)
            ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
            ax.set_aspect('equal', adjustable='datalim')
            plt.tight_layout()
            if save_dir:
                p = os.path.join(save_dir, f'data_distribution_prodhon_n{n_val}.png')
                plt.savefig(p, dpi=300, bbox_inches='tight')
            plt.close()

        # --- Barreto 数据集（3张特色分布图，跳过正常的Christ75） ---
        from utils.barreto_loader import load_barreto_instance, BARRETO_DIR, BARRETO_INSTANCE_CONFIG
        barreto_picks = [
            ('coordDas88', 'coordDas88.dat', 'Das88'),
            ('coordOr117', 'coordOr117.dat', 'Or117'),
            ('coordGaspelle6', 'coordGaspelle6.dat', 'Gaspelle6'),
        ]
        for bkey, bfile, blabel in barreto_picks:
            filepath = os.path.join(BARRETO_DIR, bfile)
            if not os.path.exists(filepath):
                continue
            prob = load_barreto_instance(filepath, seed=42)

            fig, ax = plt.subplots(figsize=figsize)
            tx = [tp.x for tp in prob.task_points]
            ty = [tp.y for tp in prob.task_points]
            ax_p = [ap.x for ap in prob.candidate_airports]
            ay_p = [ap.y for ap in prob.candidate_airports]

            # 巡检点 — 用巡检时间映射颜色(Oranges配色，区别于Prodhon的steelblue)
            times = [tp.inspect_time for tp in prob.task_points]
            norm_t = plt.Normalize(min(times), max(times))
            sc = ax.scatter(tx, ty, c=times, cmap='Oranges', s=65, zorder=2,
                           norm=norm_t, edgecolors='#333333', linewidths=0.8, alpha=0.85)
            cbar = plt.colorbar(sc, ax=ax, shrink=0.65, pad=0.02)
            cbar.set_label('巡检时间(min)', fontsize=FONT_SIZES['label'])
            cbar.ax.tick_params(labelsize=FONT_SIZES['tick']-2)

            # 候选机场
            ax.scatter(ax_p, ay_p, c='white', s=200, marker='s', zorder=3,
                      edgecolors='#d62728', linewidths=2.0, label='候选机场')

            cfg = BARRETO_INSTANCE_CONFIG.get(bkey, {})
            n_val = len(prob.task_points)
            k_val = cfg.get('k', '?')
            ax.set_title(f'{blabel} ($n$={n_val}, $K$={k_val})',
                        fontsize=FONT_SIZES['title'], fontweight='bold')
            ax.set_xlabel('X 坐标 (m)', fontsize=FONT_SIZES['label'])
            ax.set_ylabel('Y 坐标 (m)', fontsize=FONT_SIZES['label'])
            ax.legend(fontsize=FONT_SIZES['legend'], loc='upper right', markerscale=1.2, framealpha=0.9, edgecolor='0.7')
            ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
            ax.set_aspect('equal', adjustable='datalim')
            plt.tight_layout()
            if save_dir:
                p = os.path.join(save_dir, f'data_distribution_barreto_{blabel}.png')
                plt.savefig(p, dpi=300, bbox_inches='tight')
            plt.close()

        # --- 常州数据集（含经纬度底图） ---
        ResultVisualizer._plot_changzhou_with_map(save_dir, figsize)

    @staticmethod
    def _plot_changzhou_with_map(save_dir: str, figsize: Tuple[int, int]):
        """常州数据分布图 — 带经纬度底图背景"""
        import pandas as pd
        from utils.real_data_loader import coord_to_meters

        csv_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            '真实光伏数据分析', '数据文件', 'test_case_超大规模_100_n100.csv'
        )
        df = pd.read_csv(csv_path, encoding='utf-8-sig')
        lats = df['latitude'].values
        lons = df['longitude'].values
        areas = df['Area'].values

        # 经纬度 → 平面坐标（与 real_data_loader 一致）
        x_m, y_m = coord_to_meters(lats, lons)

        # 候选机场坐标
        from utils.real_data_loader import generate_candidate_airports, compute_inspect_time
        from utils.problem import TaskPoint
        task_points = []
        for i in range(len(df)):
            task_points.append(TaskPoint(id=i, x=float(x_m[i]), y=float(y_m[i]),
                                         inspect_time=compute_inspect_time(areas[i])))
        airports = generate_candidate_airports(task_points, k_values=[3, 7], perturbation=100.0, seed=42)

        ref_lat = lats.mean()
        ref_lon = lons.mean()

        # ---- 绘制 ----
        use_basemap = False
        try:
            import contextily as ctx
            import geopandas as gpd
            from shapely.geometry import Point

            gdf_tasks = gpd.GeoDataFrame(
                {'name': [f'T{i}' for i in range(len(lats))]},
                geometry=[Point(lon, lat) for lon, lat in zip(lons, lats)],
                crs='EPSG:4326'
            )
            ap_lons_list = [ref_lon + ap.x / (111320 * np.cos(np.radians(ref_lat))) for ap in airports]
            ap_lats_list = [ref_lat + ap.y / 110540 for ap in airports]
            gdf_airports = gpd.GeoDataFrame(
                {'name': [f'A{ap.id}' for ap in airports]},
                geometry=[Point(lon, lat) for lon, lat in zip(ap_lons_list, ap_lats_list)],
                crs='EPSG:4326'
            )

            gdf_tasks_3857 = gdf_tasks.to_crs('EPSG:3857')
            gdf_airports_3857 = gdf_airports.to_crs('EPSG:3857')

            fig, ax = plt.subplots(figsize=(10, 9))

            # 底图（常州范围约80km，zoom=10合适）
            bounds = gdf_tasks_3857.total_bounds
            margin = 5000
            ctx.add_basemap(ax, source=ctx.providers.OpenStreetMap.Mapnik,
                          zoom=10, crs='EPSG:3857', reset_extent=False)

            ax.set_xlim(bounds[0]-margin, bounds[2]+margin)
            ax.set_ylim(bounds[1]-margin, bounds[3]+margin)

            gdf_airports_3857.plot(ax=ax, c='red', s=200, marker='s', zorder=5,
                                   edgecolors='black', linewidths=1.5, label='候选机场')
            sizes = 15 + (areas / areas.max()) * 60
            gdf_tasks_3857.plot(ax=ax, c='darkorange', s=sizes, marker='o',
                               zorder=4, edgecolors='black', linewidths=0.3,
                               alpha=0.85, label='光伏电站（巡检点）')

            import matplotlib.ticker as mticker
            def to_lon(x):
                return (x / (111320 * np.cos(np.radians(ref_lat)))) + ref_lon
            def to_lat(y):
                return (y / 110540) + ref_lat
            ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, p: f'{to_lon(x):.2f}°E'))
            ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, p: f'{to_lat(x):.2f}°N'))

            use_basemap = True
            print("[底图] contextily 底图加载成功")

        except Exception as e:
            fig, ax = plt.subplots(figsize=figsize)

            # 重合点 jitter
            from scipy.spatial.distance import cdist
            tx2 = x_m.copy()
            ty2 = y_m.copy()
            rng = np.random.default_rng(42)
            coords = np.column_stack([tx2, ty2])
            dists = cdist(coords, coords)
            np.fill_diagonal(dists, np.inf)
            for i in range(len(tx2)):
                close = np.where(dists[i] < 50)[0]
                if len(close) > 0:
                    tx2[i] += rng.uniform(-15, 15)
                    ty2[i] += rng.uniform(-15, 15)

            ax.scatter(tx2, ty2, c='darkorange', s=25, zorder=2, alpha=0.8, label='巡检点')
            ax.scatter([a.x for a in airports], [a.y for a in airports],
                      c='red', s=100, marker='s', zorder=3,
                      edgecolors='black', linewidths=0.8, label='候选机场', alpha=0.35)

            ax.set_xlabel('X 坐标 (m)', fontsize=FONT_SIZES['label'])
            ax.set_ylabel('Y 坐标 (m)', fontsize=FONT_SIZES['label'])
            ax.set_aspect('equal', adjustable='datalim')

        ax.set_title('常州市光伏电站分布（$n$=100）', fontsize=FONT_SIZES['title'], fontweight='bold')
        ax.legend(fontsize=FONT_SIZES['legend'], markerscale=1.2, loc='lower right')
        plt.tight_layout()

        if save_dir:
            p = os.path.join(save_dir, 'data_distribution_changzhou_n100.png')
            plt.savefig(p, dpi=300, bbox_inches='tight')
            print(f"[保存] 常州分布图(底图): {p}")
        plt.close()

    # ----------------------------------------------------------
    # 消融实验对比图（保留）
    # ----------------------------------------------------------

    @staticmethod
    def plot_ablation_comparison(
        json_paths: List[str],
        labels: Optional[List[str]] = None,
        save_path: str = None,
        figsize: Tuple[int, int] = (16, 5),
    ):
        datasets = []
        for jp in json_paths:
            with open(jp, 'r', encoding='utf-8') as f:
                datasets.append(json.load(f))

        if not datasets:
            print("没有消融实验数据")
            return

        if labels is None:
            labels = []
            for d in datasets:
                inst = d['instances'][0] if d.get('instances') else {}
                labels.append(inst.get('instance_name', 'unknown'))

        n_inst = len(datasets)
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=figsize)

        first_inst = datasets[0]['instances'][0] if datasets[0].get('instances') else {}
        all_algos = list(first_inst.get('algorithms', {}).keys())
        n_algos = len(all_algos)

        algo_base_colors = {
            'ACO-ALNS': '#d62728',
            'ACO': '#1f77b4',
            'D3-CT_k': '#17becf',
            'D10-Pareto': '#bcbd22',
            'D3+D10': '#7f7f7f',
        }
        scale_hatches = ['', '///', '...']

        for inst_idx in range(n_inst):
            instance = datasets[inst_idx]['instances'][0] if datasets[inst_idx].get('instances') else None
            if not instance:
                continue
            algo_stats = instance.get('algorithms', {})
            if not algo_stats:
                continue

            bar_width = 0.7 / n_inst
            offset = (inst_idx - n_inst / 2 + 0.5) * bar_width

            for algo_i, algo_name in enumerate(all_algos):
                runs = algo_stats.get(algo_name, [])
                if not runs:
                    continue

                f1s = [r['best_f1'] for r in runs if r.get('best_f1', float('inf')) < float('inf')]
                f2s = [r['best_f2'] for r in runs if r.get('best_f2', float('inf')) < float('inf')]
                hvs = [r['hv'] for r in runs if r.get('hv', -1) >= 0]
                if not f1s:
                    continue

                color = algo_base_colors.get(algo_name, '#aaaaaa')
                hatch = scale_hatches[inst_idx % len(scale_hatches)]

                mean_f1 = np.mean(f1s) / 1000
                std_f1 = np.std(f1s) / 1000
                ax1.bar(algo_i + offset, mean_f1, bar_width * 0.95,
                        yerr=std_f1, color=color, alpha=0.85, capsize=3,
                        hatch=hatch, edgecolor='black', linewidth=0.3)

                mean_f2 = np.mean(f2s)
                std_f2 = np.std(f2s)
                ax2.bar(algo_i + offset, mean_f2, bar_width * 0.95,
                        yerr=std_f2, color=color, alpha=0.85, capsize=3,
                        hatch=hatch, edgecolor='black', linewidth=0.3)

                if hvs:
                    mean_hv = np.mean(hvs) / 1e6
                    std_hv = np.std(hvs) / 1e6
                    ax3.bar(algo_i + offset, mean_hv, bar_width * 0.95,
                            yerr=std_hv, color=color, alpha=0.85, capsize=3,
                            hatch=hatch, edgecolor='black', linewidth=0.3)

        for ax in [ax1, ax2, ax3]:
            ax.set_xticks(np.arange(n_algos))
            ax.set_xticklabels(all_algos, fontsize=FONT_SIZES['tick'], rotation=15, ha='right')
            ax.grid(True, alpha=0.3, axis='y', linestyle='--', linewidth=0.5)

        legend_handles = []
        for i, lab in enumerate(labels):
            h = scale_hatches[i % len(scale_hatches)]
            legend_handles.append(plt.Rectangle((0, 0), 1, 1, fc='gray', alpha=0.7,
                                                 hatch=h, edgecolor='black', label=lab))
        ax1.legend(handles=legend_handles, fontsize=FONT_SIZES['legend_small'], loc='upper right')

        ax1.set_ylabel('总飞行距离 $f_1$ (km)', fontsize=FONT_SIZES['label'])
        ax1.set_title('(a) 总飞行距离', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        ax2.set_ylabel('巡检完成时间 $f_2$ $C_{max}$ (min)', fontsize=FONT_SIZES['label'])
        ax2.set_title('(b) 巡检完成时间', fontsize=FONT_SIZES['subtitle'], fontweight='bold')
        ax3.set_ylabel('超体积指标 HV ($\\times 10^6$)', fontsize=FONT_SIZES['label'])
        ax3.set_title('(c) 超体积指标', fontsize=FONT_SIZES['subtitle'], fontweight='bold')

        fig.suptitle('消融实验对比 — 完整算法 vs 各组件消融', fontsize=FONT_SIZES['title'], fontweight='bold', y=1.02)
        plt.tight_layout()

        if save_path:
            os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"[保存] 消融实验对比图: {save_path}")
        plt.close()

    # ----------------------------------------------------------
    # 一键绘制所有图
    # ----------------------------------------------------------

    def plot_all(self, save_dir=None, instance_idx=0, run_idx=0):
        if save_dir is None:
            save_dir = _DEFAULT_FIG_DIR
        os.makedirs(save_dir, exist_ok=True)
        instance = self.get_instance(instance_idx)
        name = instance['instance_name']

        print(f"\n[ResultVisualizer] 批量绘制 {name} 的所有图表...")

        # 1. 路径图（每算法一张）
        self.plot_route_single(instance_idx=instance_idx, run_idx=run_idx,
                               save_dir=save_dir, criterion='f1')

        # 2. Pareto 前沿对比
        self.plot_pareto_comparison(
            instance_idx=instance_idx, run_idx=run_idx,
            save_path=os.path.join(save_dir, f'{name}_pareto.png'))

        # 3. 收敛曲线（3张独立图）
        self.plot_convergence_f1(instance_idx=instance_idx, run_idx=run_idx,
                                  save_path=os.path.join(save_dir, f'{name}_convergence_f1.png'))
        self.plot_convergence_f2(instance_idx=instance_idx, run_idx=run_idx,
                                  save_path=os.path.join(save_dir, f'{name}_convergence_f2.png'))
        self.plot_convergence_hv(instance_idx=instance_idx, run_idx=run_idx,
                                  save_path=os.path.join(save_dir, f'{name}_convergence_hv.png'))

        # 4. 机场选择对比
        self.plot_airport_selection(
            instance_idx=instance_idx, run_idx=run_idx, criterion='f1',
            save_path=os.path.join(save_dir, f'{name}_airport_selection.png'))

        # 5. 统计摘要
        self.plot_instance_summary(
            instance_idx=instance_idx,
            save_path=os.path.join(save_dir, f'{name}_summary.png'))

        print(f"\n[完成] 所有图表已保存到: {os.path.abspath(save_dir)}")


# ============================================================
# 聚类可视化（独立函数）
# ============================================================

def plot_clustering(save_dir: str = None, figsize: Tuple[int, int] = (10, 8)):
    """多尺度聚类可视化 — 常州数据4个规模各一张图

    展示 KMeans 聚类如何将光伏电站分组，不同 K 值对应不同层级。
    用于论文附录。
    """
    import pandas as pd
    from sklearn.cluster import KMeans
    from utils.real_data_loader import coord_to_meters, compute_inspect_time, CHANGZHOU_CONFIG
    from utils.problem import TaskPoint

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    base_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        '真实光伏数据分析', '数据文件'
    )

    scale_labels = {20: '小规模', 40: '中规模', 80: '大规模', 100: '超大规模'}

    for n_val, cfg in CHANGZHOU_CONFIG.items():
        csv_path = os.path.join(base_dir, cfg['csv'])
        if not os.path.exists(csv_path):
            print(f"  文件不存在: {csv_path}")
            continue

        df = pd.read_csv(csv_path, encoding='utf-8-sig')
        lats, lons, areas = df['latitude'].values, df['longitude'].values, df['Area'].values
        x_m, y_m = coord_to_meters(lats, lons)

        # 构建任务点
        task_points = [TaskPoint(id=i, x=float(x_m[i]), y=float(y_m[i]),
                                 inspect_time=compute_inspect_time(areas[i]))
                       for i in range(len(df))]

        coords = np.array([(tp.x, tp.y) for tp in task_points])
        weights = np.array([tp.inspect_time for tp in task_points])

        fig, ax = plt.subplots(figsize=figsize)

        # 对每个 K 值做聚类，用不同颜色展示分组
        k_values = cfg['k_values']
        cluster_colors = plt.cm.Set1.colors

        all_centers = []
        for ki, k in enumerate(k_values):
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = kmeans.fit_predict(coords, sample_weight=weights)
            centers = kmeans.cluster_centers_
            all_centers.append(centers)

            color = cluster_colors[ki * 2]
            for ci in range(k):
                mask = labels == ci
                ax.scatter(coords[mask, 0], coords[mask, 1], c=[color], s=30,
                          alpha=0.6, zorder=2, edgecolors='black', linewidths=0.2)

            # 绘制聚类中心
            ax.scatter(centers[:, 0], centers[:, 1], c=[color], s=250, marker='*',
                      zorder=5, edgecolors='black', linewidths=1.5,
                      label=f'$K$={k}（{"区域级" if ki == 0 else "社区级"}）中心')

        # 合并所有中心作为候选机场
        all_centers = np.vstack(all_centers)
        ax.scatter(all_centers[:, 0], all_centers[:, 1], c='none', s=350, marker='D',
                  zorder=6, edgecolors='red', linewidths=2, label='候选机场（合并）')

        ax.set_xlabel('X 坐标 (m)', fontsize=FONT_SIZES['label'])
        ax.set_ylabel('Y 坐标 (m)', fontsize=FONT_SIZES['label'])
        ax.set_title(f'多尺度聚类 — 常州{scale_labels[n_val]}数据（$n$={n_val}，$K$={sum(k_values)}）',
                    fontsize=FONT_SIZES['title'], fontweight='bold')
        ax.legend(fontsize=FONT_SIZES['legend'], loc='best')
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        ax.set_aspect('equal', adjustable='datalim')
        plt.tight_layout()

        if save_dir:
            p = os.path.join(save_dir, f'clustering_changzhou_n{n_val}.png')
            plt.savefig(p, dpi=300, bbox_inches='tight')
            print(f"[保存] 聚类图 n={n_val}: {p}")
        plt.close()


# ============================================================
# 命令行入口
# ============================================================

def main():
    import argparse

    if sys.platform == 'win32':
        try:
            sys.stdout.reconfigure(encoding='utf-8')
            sys.stderr.reconfigure(encoding='utf-8')
        except Exception:
            pass

    parser = argparse.ArgumentParser(
        description='实验结果可视化工具',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python -m utils.result_visualizer
  python -m utils.result_visualizer --file results/exp.json
  python -m utils.result_visualizer --save-dir ../thesis_figures
  python -m utils.result_visualizer --mode distribution --save-dir ../thesis_figures
  python -m utils.result_visualizer --mode clustering --save-dir ../thesis_figures
        """
    )
    parser.add_argument('--file', '-f', type=str, default=None, help='实验结果 JSON 文件')
    parser.add_argument('--save-dir', '-o', type=str, default=os.path.join(os.path.dirname(_PROJECT_ROOT), 'thesis_figures'), help='保存目录')
    parser.add_argument('--instance', '-i', type=int, default=0, help='实例索引')
    parser.add_argument('--run', '-r', type=int, default=0, help='运行索引')
    parser.add_argument('--mode', '-m', type=str, default='all',
                        choices=['all', 'distribution', 'clustering', 'route', 'pareto',
                                 'convergence', 'summary'],
                        help='绘图模式（默认 all）')

    args = parser.parse_args()

    # 独立模式（不需要 JSON）
    if args.mode == 'distribution':
        ResultVisualizer.plot_data_distribution(save_dir=args.save_dir)
        return
    elif args.mode == 'clustering':
        plot_clustering(save_dir=args.save_dir)
        return

    # 需要 JSON 的模式
    if args.file:
        json_path = args.file
    else:
        from utils.experiment_utils import get_latest_result
        json_path = get_latest_result()
        if not json_path:
            print("未找到任何实验结果文件。请先运行实验。")
            sys.exit(1)

    viz = ResultVisualizer(json_path)

    if args.mode == 'route':
        viz.plot_route_single(instance_idx=args.instance, run_idx=args.run, save_dir=args.save_dir)
    elif args.mode == 'pareto':
        viz.plot_pareto_comparison(instance_idx=args.instance, run_idx=args.run,
                                    save_path=os.path.join(args.save_dir, 'pareto.png'))
    elif args.mode == 'convergence':
        name = viz.get_instance(args.instance)['instance_name']
        viz.plot_convergence_f1(instance_idx=args.instance, run_idx=args.run,
                                 save_path=os.path.join(args.save_dir, f'{name}_convergence_f1.png'))
        viz.plot_convergence_f2(instance_idx=args.instance, run_idx=args.run,
                                 save_path=os.path.join(args.save_dir, f'{name}_convergence_f2.png'))
        viz.plot_convergence_hv(instance_idx=args.instance, run_idx=args.run,
                                 save_path=os.path.join(args.save_dir, f'{name}_convergence_hv.png'))
    elif args.mode == 'summary':
        viz.plot_instance_summary(instance_idx=args.instance,
                                   save_path=os.path.join(args.save_dir, 'summary.png'))
    else:
        viz.plot_all(save_dir=args.save_dir, instance_idx=args.instance, run_idx=args.run)


if __name__ == '__main__':
    main()

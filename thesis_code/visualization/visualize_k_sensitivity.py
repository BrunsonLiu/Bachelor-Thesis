"""K敏感性实验可视化 — 与 result_visualizer.py 风格统一
=============================================================
配色方案：采用高区分度学术离散色板（与算法对比的离散配色区分），
字体、标题、轴标签、网格等格式完全对齐 result_visualizer.py。
"""
import json, glob, sys, os
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams

from utils.result_visualizer import FONT_SIZES

# ============ 字体配置 ======
rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS', 'DejaVu Sans']
rcParams['axes.unicode_minus'] = False
rcParams['font.size'] = FONT_SIZES['base']
rcParams['figure.dpi'] = 150
rcParams['savefig.dpi'] = 300
rcParams['legend.framealpha'] = 0.9
rcParams['legend.edgecolor'] = '0.7'

# ============ 字号快捷引用（来源: FONT_SIZES） ============
TITLE_SIZE = FONT_SIZES['title']
LABEL_SIZE = FONT_SIZES['label']
LEGEND_SIZE = FONT_SIZES['legend']
TICK_SIZE = FONT_SIZES['tick']
ANNOTATE_SIZE = FONT_SIZES['annotate']

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "k_sensitivity")
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
OUTPUT_DIR = os.path.join(os.path.dirname(_PROJECT_ROOT), 'thesis_figures', 'k_sensitivity')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============ K敏感性配色（学术期刊风格，高区分度离散色板） ============
# 7色：深蓝→紫→深绿→橙→玫红→黄绿→灰紫，色相间隔≥30°，Pareto图7线清晰可辨
K_COLORS = ['#1f77b4', '#7b3294', '#008837', '#d95f02',
            '#e7298a', '#66a61e', '#7570b3']


def get_k_color(idx, total):
    """获取K值对应的颜色（高区分度离散色板）"""
    if total <= len(K_COLORS):
        return K_COLORS[idx % len(K_COLORS)]
    # 如果K值太多，用HSL黄金比例分散
    import colorsys
    hue = (idx * 0.618033988749895) % 1.0
    r, g, b = colorsys.hls_to_rgb(hue, 0.45, 0.75)
    return f'#{int(r*255):02x}{int(g*255):02x}{int(b*255):02x}'


# ============ Load data ============
def load_all_data():
    data = {}
    files = sorted(glob.glob(os.path.join(DATA_DIR, "*.json")))
    for f in files:
        d = json.load(open(f, 'r', encoding='utf-8'))
        inst = d['instances'][0]
        K = inst['K']
        runs = list(inst['algorithms'].values())[0]
        data[K] = runs
    return data


def get_pareto_solutions(runs):
    """合并所有seed的Pareto解，f1转km，f2保留min"""
    all_sols = []
    for run in runs:
        for sol in run.get('solutions', []):
            f1 = sol.get('f1', 0) / 1000.0  # m -> km
            f2 = sol.get('f2', 0)
            if f1 > 0 and f2 > 0:
                all_sols.append((f1, f2))
    return all_sols


def non_dominated_sort(sols):
    sols = sorted(sols, key=lambda x: (x[0], x[1]))
    front = []
    for s in sols:
        dominated = False
        for f in front:
            if f[0] <= s[0] and f[1] <= s[1] and (f[0] < s[0] or f[1] < s[1]):
                dominated = True
                break
        if not dominated:
            front = [f for f in front if not (s[0] <= f[0] and s[1] <= f[1] and (s[0] < f[0] or s[1] < f[1]))]
            front.append(s)
    return sorted(front, key=lambda x: x[0])


def main():
    data = load_all_data()
    K_values = sorted(data.keys())
    n_K = len(K_values)
    print(f"已加载 K={K_values}，共 {n_K} 组")

    # ============ 图1：Pareto前沿对比 ============
    fig1, ax1 = plt.subplots(figsize=(10, 7.5))
    
    for i, K in enumerate(K_values):
        sols = get_pareto_solutions(data[K])
        front = non_dominated_sort(sols)
        color = get_k_color(i, n_K)
        if front:
            f1s, f2s = zip(*front)
            ax1.scatter(f1s, f2s, c=[color], s=30, alpha=0.7, label=f'$K$={K}', zorder=3)
            ax1.plot(f1s, f2s, c=color, alpha=0.4, linewidth=1.2, zorder=2)
    
    ax1.set_xlabel('总飞行距离 $f_1$ (km)', fontsize=LABEL_SIZE)
    ax1.set_ylabel('巡检完成时间 $f_2$ $C_{max}$ (min)', fontsize=LABEL_SIZE)
    ax1.set_title('不同机场数量下的 Pareto 前沿对比', fontsize=TITLE_SIZE, fontweight='bold')
    ax1.legend(loc='upper right', fontsize=LEGEND_SIZE, framealpha=0.9)
    ax1.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
    fig1.tight_layout()
    fig1.savefig(os.path.join(OUTPUT_DIR, 'k_sensitivity_pareto_front.png'), bbox_inches='tight')
    print(f"已保存: {OUTPUT_DIR}/k_sensitivity_pareto_front.png")
    plt.close(fig1)
    
    # ============ 计算统计量 ============
    stats = {}
    for K in K_values:
        runs = data[K]
        hvs = [r['hv'] for r in runs if r.get('hv', 0) > 0]
    
        f1_bests, f2_bests = [], []
        f1_means, f2_means = [], []
    
        for run in runs:
            sols = run.get('solutions', [])
            f1s = [s['f1'] / 1000.0 for s in sols if s.get('f1', 0) > 0]  # m -> km
            f2s = [s['f2'] for s in sols if s.get('f2', 0) > 0]
            if f1s:
                f1_bests.append(min(f1s))
                f2_bests.append(min(f2s))
                f1_means.append(np.mean(f1s))
                f2_means.append(np.mean(f2s))
    
        # 空机场统计
        total_sols = 0
        empty_sols = 0
        for run in runs:
            for sol in run.get('solutions', []):
                total_sols += 1
                oa = sol.get('open_airports', [])
                routes = sol.get('routes', {})
                used = sum(1 for a in oa if routes.get(str(a), routes.get(a, [])))
                if used < len(oa):
                    empty_sols += 1
    
        stats[K] = {
            'hv_mean': np.mean(hvs) if hvs else 0,
            'hv_std': np.std(hvs) if hvs else 0,
            'f1_best': min(f1_bests) if f1_bests else 0,
            'f2_best': min(f2_bests) if f2_bests else 0,
            'f1_mean_of_bests': np.mean(f1_bests) if f1_bests else 0,
            'f2_mean_of_bests': np.mean(f2_bests) if f2_bests else 0,
            'f1_mean': np.mean(f1_means) if f1_means else 0,
            'f2_mean': np.mean(f2_means) if f2_means else 0,
            'empty_rate': empty_sols / total_sols * 100 if total_sols > 0 else 0,
            'total_sols': total_sols,
            'empty_sols': empty_sols,
        }
    
    print("\n=== K敏感性统计 ===")
    print(f"{'K':>3} | {'HV均值(M)':>10} | {'f1最优(km)':>11} | {'f1均值(km)':>11} | {'f2最优(min)':>11} | {'f2均值(min)':>11} | {'空机场%':>8}")
    print("-" * 80)
    for K in K_values:
        s = stats[K]
        print(f"{K:>3} | {s['hv_mean']/1e6:>10.2f} | {s['f1_best']:>11.2f} | {s['f1_mean']:>11.2f} | {s['f2_best']:>11.1f} | {s['f2_mean']:>11.1f} | {s['empty_rate']:>7.1f}%")
    
    # ============ 图2：HV趋势 + 边际增益 ============
    fig2, ax2a = plt.subplots(figsize=(10, 6.5))
    K_arr = np.array(K_values)
    hv_means = np.array([stats[K]['hv_mean'] / 1e6 for K in K_values])
    hv_stds = np.array([stats[K]['hv_std'] / 1e6 for K in K_values])
    
    ax2a.plot(K_arr, hv_means, 'o-', color='#1565c0', linewidth=2.5, markersize=8, label='HV 均值', zorder=3)
    ax2a.fill_between(K_arr, hv_means - hv_stds, hv_means + hv_stds, alpha=0.15, color='#1565c0')
    ax2a.set_xlabel('机场数量 $K$', fontsize=LABEL_SIZE)
    ax2a.set_ylabel('HV 均值（$\\times 10^6$）', fontsize=LABEL_SIZE, color='#1565c0')
    ax2a.tick_params(axis='y', labelcolor='#1565c0', labelsize=TICK_SIZE)
    ax2a.tick_params(axis='x', labelsize=TICK_SIZE)
    ax2a.set_xticks(K_arr)
    
    ax2b = ax2a.twinx()
    marginal_gains = []
    for i in range(1, len(K_values)):
        gain = (hv_means[i] - hv_means[i-1]) / hv_means[i-1] * 100
        marginal_gains.append(gain)
    ORANGE = '#c85a10'  # 深橙色
    ax2b.bar(K_arr[1:], marginal_gains, alpha=0.70, color=ORANGE, width=0.5, label='边际增益 (%)')
    ax2b.set_ylabel('HV 边际增益 (%)', fontsize=LABEL_SIZE, color=ORANGE)
    ax2b.tick_params(axis='y', labelcolor=ORANGE, labelsize=TICK_SIZE)
    
    for i, gain in enumerate(marginal_gains):
        ax2b.annotate(f'{gain:.1f}%', (K_arr[i+1], gain),
                      textcoords="offset points", xytext=(0, 8),
                      ha='center', fontsize=ANNOTATE_SIZE, color='#b35a08', fontweight='bold')
    
    ax2a.set_title('HV 趋势与边际增益随机场数量的变化', fontsize=TITLE_SIZE, fontweight='bold')
    lines1, labels1 = ax2a.get_legend_handles_labels()
    lines2, labels2 = ax2b.get_legend_handles_labels()
    ax2a.legend(lines1 + lines2, labels1 + labels2, loc='center right', fontsize=LEGEND_SIZE)
    ax2a.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
    fig2.tight_layout()
    fig2.savefig(os.path.join(OUTPUT_DIR, 'k_sensitivity_hv_trend.png'), bbox_inches='tight')
    print(f"已保存: {OUTPUT_DIR}/k_sensitivity_hv_trend.png")
    plt.close(fig2)
    
    # ============ 图3：f1/f2 趋势 ============
    fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(16, 7))
    
    f1_bests = [stats[K]['f1_best'] for K in K_values]
    f1_means = [stats[K]['f1_mean'] for K in K_values]
    f1_mean_bests = [stats[K]['f1_mean_of_bests'] for K in K_values]
    
    ax3a.plot(K_arr, f1_bests, 's-', color='#c62828', linewidth=2, markersize=7, label='$f_1$ 最优')
    ax3a.plot(K_arr, f1_mean_bests, 'D-', color='#e53935', linewidth=2, markersize=7, label='$f_1$ 最优均值（5次）')
    ax3a.plot(K_arr, f1_means, 'o--', color='#ef9a9a', linewidth=1.5, markersize=6, label='$f_1$ 总体均值')
    ax3a.set_xlabel('机场数量 $K$', fontsize=LABEL_SIZE)
    ax3a.set_ylabel('总飞行距离 $f_1$ (km)', fontsize=LABEL_SIZE)
    ax3a.set_title('$f_1$ 随机场数量的变化', fontsize=TITLE_SIZE, fontweight='bold')
    ax3a.legend(fontsize=LEGEND_SIZE)
    ax3a.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
    ax3a.set_xticks(K_arr)
    ax3a.tick_params(labelsize=TICK_SIZE)
    
    f2_bests = [stats[K]['f2_best'] for K in K_values]
    f2_means = [stats[K]['f2_mean'] for K in K_values]
    f2_mean_bests = [stats[K]['f2_mean_of_bests'] for K in K_values]
    
    ax3b.plot(K_arr, f2_bests, 's-', color='#0d47a1', linewidth=2, markersize=7, label='$f_2$ 最优')
    ax3b.plot(K_arr, f2_mean_bests, 'D-', color='#1565c0', linewidth=2, markersize=7, label='$f_2$ 最优均值（5次）')
    ax3b.plot(K_arr, f2_means, 'o--', color='#90caf9', linewidth=1.5, markersize=6, label='$f_2$ 总体均值')
    ax3b.set_xlabel('机场数量 $K$', fontsize=LABEL_SIZE)
    ax3b.set_ylabel('巡检完成时间 $f_2$ (min)', fontsize=LABEL_SIZE)
    ax3b.set_title('$f_2$ 随机场数量的变化', fontsize=TITLE_SIZE, fontweight='bold')
    ax3b.legend(fontsize=LEGEND_SIZE)
    ax3b.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
    ax3b.set_xticks(K_arr)
    ax3b.tick_params(labelsize=TICK_SIZE)
    
    fig3.tight_layout()
    fig3.savefig(os.path.join(OUTPUT_DIR, 'k_sensitivity_objectives.png'), bbox_inches='tight')
    print(f"已保存: {OUTPUT_DIR}/k_sensitivity_objectives.png")
    plt.close(fig3)
    
    # ============ 图4：空机场现象 ============
    fig4, ax4 = plt.subplots(figsize=(9, 6))
    
    empty_rates = [stats[K]['empty_rate'] for K in K_values]
    bar_colors = ['#4a7c8f' if r == 0 else '#b3584c' for r in empty_rates]
    bars = ax4.bar(K_arr, empty_rates,
                   color=bar_colors, width=0.6, edgecolor='white', linewidth=1.5)
    
    for i, (K, rate) in enumerate(zip(K_values, empty_rates)):
        if rate > 0:
            ax4.text(K, rate + 0.3, f'{rate:.1f}%\n({stats[K]["empty_sols"]}/{stats[K]["total_sols"]})',
                    ha='center', va='bottom', fontsize=ANNOTATE_SIZE, fontweight='bold', color='#8c3a2e')
        else:
            ax4.text(K, 0.3, '0%', ha='center', va='bottom', fontsize=ANNOTATE_SIZE, color='#3a6473')
    
    ax4.set_xlabel('机场数量 $K$', fontsize=LABEL_SIZE)
    ax4.set_ylabel('含空机场的解占比 (%)', fontsize=LABEL_SIZE)
    ax4.set_title('空机场现象随机场数量的变化', fontsize=TITLE_SIZE, fontweight='bold')
    ax4.set_xticks(K_arr)
    ax4.tick_params(labelsize=TICK_SIZE)
    ax4.grid(True, alpha=0.3, axis='y', linestyle='--', linewidth=0.5)
    fig4.tight_layout()
    fig4.savefig(os.path.join(OUTPUT_DIR, 'k_sensitivity_empty_airport.png'), bbox_inches='tight')
    print(f"已保存: {OUTPUT_DIR}/k_sensitivity_empty_airport.png")
    plt.close(fig4)
    
    # ============ 论文表格数据 ============
    print("\n\n=== 论文表格数据 ===")
    print(f"{'K':>3} | {'HV均值(x10^6)':>13} | {'HV标准差':>7} | {'f1最优(km)':>11} | {'f1均值(km)':>11} | {'f2最优(min)':>12} | {'f2均值(min)':>12} | {'空机场(%)':>9}")
    print("-" * 100)
    for K in K_values:
        s = stats[K]
        print(f"{K:>3} | {s['hv_mean']/1e6:>13.2f} | {s['hv_std']/1e6:>7.2f} | {s['f1_best']:>11.2f} | {s['f1_mean']:>11.2f} | {s['f2_best']:>12.1f} | {s['f2_mean']:>12.1f} | {s['empty_rate']:>9.1f}")
    
    print(f"\n=== 所有图表已保存到 {OUTPUT_DIR}/ ===")


if __name__ == '__main__':
    main()

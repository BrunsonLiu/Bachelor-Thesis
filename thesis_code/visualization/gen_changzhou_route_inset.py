"""生成常州n=100路径图（全局+inset放大镜效果，航次用线型区分）"""
import os, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch
import matplotlib.lines as mlines
from scipy.cluster.hierarchy import fcluster, linkage

import sys as _sys
_sys.stdout.reconfigure(encoding='utf-8')

from utils.real_data_loader import build_lrp_from_n
from utils.result_visualizer import FONT_SIZES

# 学术风格
plt.rcParams.update({
    'font.sans-serif': ['SimHei'],
    'axes.unicode_minus': False,
    'font.size': FONT_SIZES['base'],
    'axes.linewidth': 1.0,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'legend.framealpha': 0.9,
    'legend.edgecolor': '0.7',
})

# 机场统一颜色（所有机场用同一种颜色）
AIRPORT_COLOR = '#2c3e50'  # 深蓝灰色
DEFAULT_COLOR = '#888888'

# 航次颜色（不同航次用不同颜色）
TRIP_COLORS = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6', '#1abc9c']

# 航次线型
TRIP_LINESTYLES = ['-', '--', ':', '-.', (0, (3, 1, 1, 1, 1, 1))]
TRIP_LABELS = ['第1航次', '第2航次', '第3航次', '第4航次', '第5+航次']


def load_solution(json_path, instance_idx=0, run_idx=0, criterion='f1'):
    """加载解数据"""
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    inst = data['instances'][instance_idx]
    algo_runs = inst['algorithms']['ACO-ALNS']
    if not algo_runs or run_idx >= len(algo_runs):
        return None, None
    
    run = algo_runs[run_idx]
    solutions = run.get('solutions', [])
    if not solutions:
        return None, None
    
    if criterion == 'f1':
        sol = min(solutions, key=lambda s: s.get('f1', float('inf')))
    else:
        sol = min(solutions, key=lambda s: s.get('f2', float('inf')))
    
    return sol, inst.get('instance_name', '')


def find_densest_cluster(task_points, n_clusters=6):
    """找到最适合放大的聚类"""
    coords = np.array([(tp.x, tp.y) for tp in task_points])
    Z = linkage(coords, method='ward')
    labels = fcluster(Z, t=n_clusters, criterion='maxclust')
    
    best_cluster = None
    best_score = -1
    best_bbox = None
    
    for c in range(1, n_clusters + 1):
        mask = labels == c
        n_pts = mask.sum()
        if n_pts < 5 or n_pts > 40:
            continue
        cx = coords[mask, 0]
        cy = coords[mask, 1]
        span_x = cx.max() - cx.min()
        span_y = cy.max() - cy.min()
        span_km = max(span_x, span_y) / 1000
        if span_km > 30:
            continue
        area = max(span_x * span_y, 1.0)
        density = n_pts / area
        score = density * np.sqrt(n_pts)
        if score > best_score:
            best_score = score
            best_cluster = c
            pad_x = span_x * 0.35
            pad_y = span_y * 0.35
            best_bbox = (cx.min() - pad_x, cx.max() + pad_x,
                        cy.min() - pad_y, cy.max() + pad_y)
    
    if best_cluster is None:
        best_density = 0
        for c in range(1, n_clusters + 1):
            mask = labels == c
            n_pts = mask.sum()
            if n_pts < 3:
                continue
            cx = coords[mask, 0]
            cy = coords[mask, 1]
            span_x = cx.max() - cx.min()
            span_y = cy.max() - cy.min()
            area = max(span_x * span_y, 1.0)
            density = n_pts / area
            if density > best_density:
                best_density = density
                best_cluster = c
                pad_x = span_x * 0.35
                pad_y = span_y * 0.35
                best_bbox = (cx.min() - pad_x, cx.max() + pad_x,
                            cy.min() - pad_y, cy.max() + pad_y)
    
    return labels, best_cluster, best_bbox


def get_linestyle(trip_idx):
    """获取航次对应的线型"""
    if trip_idx < len(TRIP_LINESTYLES):
        return TRIP_LINESTYLES[trip_idx]
    return TRIP_LINESTYLES[-1]


def plot_route_with_inset(problem, sol, instance_name, save_path,
                           n_clusters=6, figsize=(10, 8)):
    """绘制全局路径图+左下角inset放大镜"""
    
    open_airports = set(sol['open_airports'])
    routes = sol['routes']
    
    # 找密集区
    labels, dense_cluster, inset_bbox = find_densest_cluster(
        problem.task_points, n_clusters)
    
    fig, ax_main = plt.subplots(figsize=figsize)
    
    # ===== 主图 =====
    
    # 候选机场（未开启）
    for airport in problem.candidate_airports:
        if airport.id not in open_airports:
            ax_main.scatter(airport.x / 1000, airport.y / 1000,
                          c='lightgray', s=40, marker='s',
                          zorder=4, edgecolors='gray', linewidths=0.5, alpha=0.4)
    
    # 巡检点（高亮密集簇）
    for i, tp in enumerate(problem.task_points):
        c = '#ff7f0e' if labels[i] == dense_cluster else 'steelblue'
        alpha = 0.9 if labels[i] == dense_cluster else 0.7
        ax_main.scatter(tp.x / 1000, tp.y / 1000,
                      c=c, s=18, marker='o',
                      zorder=3, edgecolors=c, linewidths=0.5, alpha=alpha)
    
    # 路径——按机场颜色+航次线型
    route_legend_handles = []
    drawn_trip_types = set()  # 避免图例重复
    
    for airport_id in sorted(open_airports):
        ap_str = str(airport_id)
        if ap_str not in routes:
            continue
        ap_coords = problem.get_airport_coords(airport_id)
        
        # 机场标记（改用圆形，带黑色边框）- 所有机场用统一颜色
        ax_main.scatter(ap_coords[0] / 1000, ap_coords[1] / 1000,
                      c=AIRPORT_COLOR, s=120, marker='o',
                      zorder=5, edgecolors='black', linewidths=1.5)
        
        # 画该机场的航线 - 不同航次用不同颜色
        for trip_idx, trip in enumerate(routes[ap_str]):
            if not trip:
                continue
            ls = get_linestyle(trip_idx)
            trip_color = TRIP_COLORS[trip_idx] if trip_idx < len(TRIP_COLORS) else TRIP_COLORS[-1]
            xs = [ap_coords[0] / 1000]
            ys = [ap_coords[1] / 1000]
            for task_id in trip:
                tx, ty = problem.get_task_coords(task_id)
                xs.append(tx / 1000)
                ys.append(ty / 1000)
            xs.append(ap_coords[0] / 1000)
            ys.append(ap_coords[1] / 1000)
            line = ax_main.plot(xs, ys, c=trip_color, linewidth=1.5,
                        linestyle=ls, zorder=2)[0]
            # 添加箭头表示飞行方向（每个航段都加）
            for i in range(len(xs)-1):
                ax_main.annotate('', xy=(xs[i+1], ys[i+1]), 
                                xytext=(xs[i], ys[i]),
                                arrowprops=dict(arrowstyle='->', color=trip_color, lw=1.2))
    
    # inset虚线框（主图上标注放大区域）
    inset_x1, inset_x2 = inset_bbox[0] / 1000, inset_bbox[1] / 1000
    inset_y1, inset_y2 = inset_bbox[2] / 1000, inset_bbox[3] / 1000
    
    rect = plt.Rectangle((inset_x1, inset_y1),
                         inset_x2 - inset_x1, inset_y2 - inset_y1,
                         fill=False, edgecolor='#ff7f0e', linewidth=1.5,
                         linestyle='--', zorder=6, alpha=0.8)
    ax_main.add_patch(rect)
    
    # ===== Inset放大图（右下角）=====
    ax_inset = fig.add_axes([0.62, 0.08, 0.30, 0.30])  # [left, bottom, width, height]
    
    # 重绘密集区内容
    for airport in problem.candidate_airports:
        if airport.id not in open_airports:
            ax_inset.scatter(airport.x / 1000, airport.y / 1000,
                           c='lightgray', s=50, marker='s',
                           zorder=4, edgecolors='gray', linewidths=0.5, alpha=0.4)
    
    for i, tp in enumerate(problem.task_points):
        ax_inset.scatter(tp.x / 1000, tp.y / 1000,
                       c='steelblue', s=30, marker='o',
                       zorder=3, edgecolors='steelblue', linewidths=0.6, alpha=0.9)
    
    for airport_id in sorted(open_airports):
        ap_str = str(airport_id)
        if ap_str not in routes:
            continue
        ap_coords = problem.get_airport_coords(airport_id)
        
        # 重绘机场（圆形，统一颜色）
        ax_inset.scatter(ap_coords[0] / 1000, ap_coords[1] / 1000,
                       c=AIRPORT_COLOR, s=150, marker='o',
                       zorder=5, edgecolors='black', linewidths=1.5)
        
        # 机场编号
        if (inset_bbox[0] <= ap_coords[0] <= inset_bbox[1] and
            inset_bbox[2] <= ap_coords[1] <= inset_bbox[3]):
            ax_inset.annotate(f'D{airport_id}', (ap_coords[0] / 1000, ap_coords[1] / 1000),
                            fontsize=FONT_SIZES['annotate'], fontweight='bold', color='black',
                            xytext=(5, 5), textcoords='offset points')
        
        # 重绘该机场的航线 - 不同航次用不同颜色
        for trip_idx, trip in enumerate(routes[ap_str]):
            if not trip:
                continue
            ls = get_linestyle(trip_idx)
            trip_color = TRIP_COLORS[trip_idx] if trip_idx < len(TRIP_COLORS) else TRIP_COLORS[-1]
            xs = [ap_coords[0] / 1000]
            ys = [ap_coords[1] / 1000]
            for task_id in trip:
                tx, ty = problem.get_task_coords(task_id)
                xs.append(tx / 1000)
                ys.append(ty / 1000)
            xs.append(ap_coords[0] / 1000)
            ys.append(ap_coords[1] / 1000)
            line = ax_inset.plot(xs, ys, c=trip_color, linewidth=1.8,
                        linestyle=ls, zorder=2)[0]
            # 添加箭头表示飞行方向（每个航段都加）
            for i in range(len(xs)-1):
                ax_inset.annotate('', xy=(xs[i+1], ys[i+1]), 
                                 xytext=(xs[i], ys[i]),
                                 arrowprops=dict(arrowstyle='->', color=trip_color, lw=1.5))
    
    # 任务点编号（inset中才标）
    for i, tp in enumerate(problem.task_points):
        if (inset_bbox[0] <= tp.x <= inset_bbox[1] and
            inset_bbox[2] <= tp.y <= inset_bbox[3]):
            ax_inset.annotate(str(tp.id), (tp.x / 1000, tp.y / 1000),
                            fontsize=FONT_SIZES['inset_tick'], alpha=0.6,
                            xytext=(2, 2), textcoords='offset points')
    
    ax_inset.set_xlim(inset_x1, inset_x2)
    ax_inset.set_ylim(inset_y1, inset_y2)
    ax_inset.set_xlabel('X (km)', fontsize=FONT_SIZES['inset_label'])
    ax_inset.set_ylabel('Y (km)', fontsize=FONT_SIZES['inset_label'])
    ax_inset.tick_params(labelsize=FONT_SIZES['inset_tick'])
    ax_inset.set_title('密集区放大', fontsize=FONT_SIZES['inset_title'], fontweight='bold')
    ax_inset.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
    ax_inset.set_aspect('equal', adjustable='datalim')
    
    # 连接线：从主图虚线框右边缘连到inset左边缘
    con1 = ConnectionPatch(xyA=(inset_x2, inset_y2), xyB=(inset_x1, inset_y2),
                           coordsA="data", coordsB="data",
                           axesA=ax_main, axesB=ax_inset,
                           color='#ff7f0e', linewidth=1.0, linestyle='--', alpha=0.5)
    con2 = ConnectionPatch(xyA=(inset_x2, inset_y1), xyB=(inset_x1, inset_y1),
                           coordsA="data", coordsB="data",
                           axesA=ax_main, axesB=ax_inset,
                           color='#ff7f0e', linewidth=1.0, linestyle='--', alpha=0.5)
    fig.add_artist(con1)
    fig.add_artist(con2)
    
    # 信息框（右上角，不遮挡）
    info = (f"$f_1$ = {sol['f1']/1000:.2f} km\n"
           f"$C_{{max}}$ = {sol['f2']:.1f} min\n"
           f"开启机场: {sorted(open_airports)}")
    ax_main.text(0.98, 0.98, info, transform=ax_main.transAxes,
               fontsize=FONT_SIZES['annotate'], verticalalignment='top', horizontalalignment='right',
               bbox=dict(boxstyle='round,pad=0.4', facecolor='lightyellow', alpha=0.9))
    
    # 图例：航次颜色 + 线型
    legend_handles = [
        mlines.Line2D([], [], color='steelblue', marker='o', linestyle='None',
                      markersize=4, markeredgecolor='steelblue',
                      markerfacecolor='white', label='巡检点'),
        mlines.Line2D([], [], color='#ff7f0e', marker='o', linestyle='None',
                      markersize=4, markeredgecolor='#ff7f0e',
                      markerfacecolor='#ff7f0e', label='密集区巡检点'),
        mlines.Line2D([], [], color=AIRPORT_COLOR, marker='o', linestyle='None',
                      markersize=6, markeredgecolor='black',
                      markerfacecolor=AIRPORT_COLOR, label='机场'),
    ]
    # 添加航次图例
    for i, (color, ls, label) in enumerate(zip(TRIP_COLORS[:5], TRIP_LINESTYLES, TRIP_LABELS)):
        handle = mlines.Line2D([], [], color=color, linewidth=2, linestyle=ls, label=label)
        legend_handles.append(handle)
    
    # 航次线型图例
    for i, (ls, label) in enumerate(zip(TRIP_LINESTYLES[:4], TRIP_LABELS[:4])):
        legend_handles.append(
            mlines.Line2D([], [], color='gray', linestyle=ls, linewidth=1.5, label=label)
        )
    
    ax_main.legend(handles=legend_handles, fontsize=FONT_SIZES['legend_small'], loc='upper left',
                  ncol=2, framealpha=0.9, edgecolor='0.7')
    
    # 坐标轴
    all_x = [tp.x for tp in problem.task_points] + [a.x for a in problem.candidate_airports]
    all_y = [tp.y for tp in problem.task_points] + [a.y for a in problem.candidate_airports]
    margin_x = (max(all_x) - min(all_x)) * 0.06 + 200
    margin_y = (max(all_y) - min(all_y)) * 0.06 + 200
    ax_main.set_xlim((min(all_x) - margin_x) / 1000, (max(all_x) + margin_x) / 1000)
    ax_main.set_ylim((min(all_y) - margin_y) / 1000, (max(all_y) + margin_y) / 1000)
    ax_main.set_xlabel('X (km)', fontsize=FONT_SIZES['label'])
    ax_main.set_ylabel('Y (km)', fontsize=FONT_SIZES['label'])
    ax_main.set_title('常州$n$=100实例距离最优解路径', fontsize=FONT_SIZES['title'], fontweight='bold')
    ax_main.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
    ax_main.set_aspect('equal', adjustable='datalim')
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"[保存] {save_path}")
    plt.close()


def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    print("加载常州n=100数据...")
    problem = build_lrp_from_n(100)
    
    result_path = os.path.join(base_dir, 'results', 'case_study',
                               'exp_常州_n100_20260409_133418.json')
    sol, inst_name = load_solution(result_path, criterion='f1')
    if sol is None:
        print("ERROR: 无法加载解数据")
        return
    
    print(f"解: f1={sol['f1']/1000:.2f}km, f2={sol['f2']:.1f}min, "
          f"开启机场={sorted(sol['open_airports'])}, 航次={sol['n_trips']}")
    
    save_dir = os.path.join(base_dir, '..', 'thesis_figures', 'case_study')
    os.makedirs(save_dir, exist_ok=True)
    
    plot_route_with_inset(
        problem, sol, inst_name,
        save_path=os.path.join(save_dir, 'changzhou_n100_route_f1_inset.png'),
        n_clusters=6,
    )
    
    print("\n完成！")


if __name__ == '__main__':
    main()

"""
MOEA/D-ACO-ALNS 对比实验可视化
==============================

生成:
  1. Pareto前沿对比图（每个实例一张）
  2. HV收敛曲线对比图
  3. 汇总统计表格

用法:
  python visualization/gen_moead_comparison_figures.py --input results/comparison_moead_aco_alns
"""

import os
import json
import argparse
from typing import List, Dict, Tuple, Optional

import numpy as np
import matplotlib.pyplot as plt
import matplotlib

matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

from utils.result_visualizer import FONT_SIZES


def load_results(input_dir: str) -> Dict:
    """加载实验结果"""
    result_file = os.path.join(input_dir, 'final_summary.json')

    if not os.path.exists(result_file):
        # 尝试加载实例级别的结果文件
        files = [f for f in os.listdir(input_dir) if f.startswith('results_') and f.endswith('.json')]
        if files:
            # 合并所有结果
            all_data = {}
            for f in files:
                with open(os.path.join(input_dir, f), 'r') as fp:
                    data = json.load(fp)
                    all_data.update(data)
            return {'raw_results': all_data}
        else:
            raise FileNotFoundError(f"找不到结果文件: {result_file}")

    with open(result_file, 'r') as f:
        return json.load(f)


def plot_pareto_comparison(results: Dict,
                            output_dir: str,
                            instances: Optional[List[str]] = None):
    """绘制 Pareto 前沿对比图"""

    raw_results = results.get('raw_results', {})

    # 获取所有实例名
    if instances is None:
        instance_names = set()
        for key in raw_results.keys():
            parts = key.rsplit('_', 1)
            if len(parts) == 2:
                instance_names.add(parts[0])
        instances = sorted(list(instance_names))

    # 算法颜色和样式配置
    algo_config = {
        'moaco_alns': {
            'label': 'MO-ACO-ALNS (加权标量化)',
            'color': '#2E86AB',
            'marker': 'o',
            'linestyle': '-'
        },
        'moead_aco_alns': {
            'label': 'MOEA/D-ACO-ALNS (Tchebycheff分解)',
            'color': '#E94F37',
            'marker': 's',
            'linestyle': '--'
        },
        'moead': {
            'label': 'MOEA/D (标准)',
            'color': '#44AF69',
            'marker': '^',
            'linestyle': ':'
        }
    }

    for instance_name in instances:
        fig, ax = plt.subplots(1, 1, figsize=(10, 8))

        for algo_name, config in algo_config.items():
            key = f"{instance_name}_{algo_name}"
            algo_results = raw_results.get(key, [])

            if not algo_results:
                continue

            # 收集所有运行的非支配解
            all_solutions = []
            for run_result in algo_results:
                if 'archive' in run_result and run_result['archive']:
                    all_solutions.extend(run_result['archive'])

            if not all_solutions:
                continue

            # 提取目标值
            f1_values = [s['objectives'][0] / 1000 for s in all_solutions]  # km
            f2_values = [s['objectives'][1] for s in all_solutions]  # min

            # 绘制散点
            ax.scatter(f1_values, f2_values,
                      c=config['color'],
                      marker=config['marker'],
                      label=config['label'],
                      alpha=0.6,
                      s=50,
                      edgecolors='white',
                      linewidths=0.5)

            # 绘制 Pareto 前沿轮廓（排序后连线）
            sorted_indices = np.argsort(f1_values)
            f1_sorted = np.array(f1_values)[sorted_indices]
            f2_sorted = np.array(f2_values)[sorted_indices]

            # 简单的下包络线
            ax.plot(f1_sorted, f2_sorted,
                   color=config['color'],
                   linestyle=config['linestyle'],
                   alpha=0.4,
                   linewidth=2)

        ax.set_xlabel('总飞行距离 $f_1$ (km)', fontsize=FONT_SIZES['label'])
        ax.set_ylabel('巡检完成时间 $C_{max}$ (min)', fontsize=FONT_SIZES['label'])
        ax.set_title(f'Pareto 前沿对比 - {instance_name}', fontsize=FONT_SIZES['title'], fontweight='bold')
        ax.legend(loc='upper right', fontsize=FONT_SIZES['legend'])
        ax.grid(True, alpha=0.3)

        # 反转y轴（C_max越小越好）
        ax.invert_yaxis()

        plt.tight_layout()

        # 保存图片
        output_file = os.path.join(output_dir, f'pareto_{instance_name}.png')
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"✓ 已保存: {output_file}")


def plot_convergence_comparison(results: Dict,
                                 output_dir: str):
    """绘制收敛曲线对比图"""

    raw_results = results.get('raw_results', {})

    # 获取实例
    instances = set()
    for key in raw_results.keys():
        parts = key.rsplit('_', 1)
        if len(parts) == 2:
            instances.add(parts[0])

    algo_config = {
        'moaco_alns': {'label': 'MO-ACO-ALNS', 'color': '#2E86AB'},
        'moead_aco_alns': {'label': 'MOEA/D-ACO-ALNS', 'color': '#E94F37'},
        'moead': {'label': 'MOEA/D', 'color': '#44AF69'}
    }

    for instance_name in sorted(instances):
        fig, ax = plt.subplots(1, 1, figsize=(12, 6))

        has_data = False

        for algo_name, config in algo_config.items():
            key = f"{instance_name}_{algo_name}"
            algo_results = raw_results.get(key, [])

            if not algo_results or 'gen_log' not in algo_results[0]:
                continue

            has_data = True

            # 取第一个种子的收敛日志作为示例
            gen_log = algo_results[0].get('gen_log', [])
            if not gen_log:
                continue

            gens = [entry['gen'] for entry in gen_log]
            hvs = [entry['hv'] for entry in gen_log]

            ax.plot(gens, hvs,
                   color=config['color'],
                   label=config['label'],
                   linewidth=2,
                   marker='o',
                   markersize=3,
                   markevery=max(1, len(gens) // 20))

        if not has_data:
            plt.close()
            continue

        ax.set_xlabel('迭代次数 (Generation)', fontsize=FONT_SIZES['label'])
        ax.set_ylabel('超体积 (HV)', fontsize=FONT_SIZES['label'])
        ax.set_title(f'收敛曲线对比 - {instance_name}', fontsize=FONT_SIZES['title'], fontweight='bold')
        ax.legend(loc='lower right', fontsize=FONT_SIZES['legend'])
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        output_file = os.path.join(output_dir, f'convergence_{instance_name}.png')
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"✓ 已保存: {output_file}")


def generate_summary_table(results: Dict, output_dir: str):
    """生成汇总统计表格"""

    summary = results.get('summary', [])

    if not summary:
        print("⚠ 没有汇总数据")
        return

    # 按实例分组
    from collections import defaultdict
    by_instance = defaultdict(list)

    for row in summary:
        by_instance[row['instance']].append(row)

    # 生成 LaTeX 表格
    latex_lines = []
    latex_lines.append("\\begin{table}[htbp]")
    latex_lines.append("\\centering")
    latex_lines.append("\\caption{MOEA/D-ACO-ALNS vs MO-ACO-ALNS 对比结果}")
    latex_lines.append("\\label{tab:moead_comparison}")
    latex_lines.append("\\wuhao")
    latex_lines.append("\\begin{tabular}{llcccc}")
    latex_lines.append("\\toprule")
    latex_lines.append("\\textbf{实例} & \\textbf{算法} & "
                       "$\\overline{\\text{HV}}$ & "
                       "$\\sigma_{\\text{HV}}$ & "
                       "$\\bar{f}_1$(km) & "
                       "$\\bar{C}_{max}$(min) \\\\")
    latex_lines.append("\\midrule")

    for instance_name in sorted(by_instance.keys()):
        rows = by_instance[instance_name]

        first = True
        for row in rows:
            algo_label = row['algorithm']
            # 格式化算法名称
            if algo_label == 'moaco_alns':
                algo_display = 'MO-ACO-ALNS'
            elif algo_label == 'moead_aco_alns':
                algo_display = '\\textbf{MOEA/D-ACO-ALNS}'
            else:
                algo_display = algo_label.upper()

            if first:
                instance_cell = instance_name
                first = False
            else:
                instance_cell = ''

            line = (f"{instance_cell} & {algo_display} & "
                   f"{row['hv_mean']:.4e} & {row['hv_std']:.4e} & "
                   f"{row['f1_mean']:.2f} & {row['f2_mean']:.1f} \\\\")
            latex_lines.append(line)

    latex_lines.append("\\bottomrule")
    latex_lines.append("\\end{tabular}")
    latex_lines.append("\\end{table}")

    # 保存 LaTeX 表格
    table_file = os.path.join(output_dir, 'comparison_table.tex')
    with open(table_file, 'w', encoding='utf-8') as f:
        f.write('\n'.join(latex_lines))

    print(f"\n✓ LaTeX 表格已保存: {table_file}")

    # 同时打印到控制台
    print("\n" + "=" * 100)
    print("汇总统计表:")
    print("=" * 100)
    print(f"{'实例':<20} {'算法':<25} {'HV均值':>15} {'HV标准差':>15} "
          f"{'f1(km)':>10} {'Cmax(min)':>12}")
    print("-" * 100)

    for instance_name in sorted(by_instance.keys()):
        rows = by_instance[instance_name]
        for row in rows:
            algo_display = row['algorithm'].replace('_', '-').upper()
            print(f"{instance_name:<20} {algo_display:<25} "
                  f"{row['hv_mean']:>15.4e} {row['hv_std']:>15.4e} "
                  f"{row['f1_mean']:>10.2f} {row['f2_mean']:>12.1f}")

    print("=" * 100)


def main():
    if sys.platform == 'win32':
        try:
            sys.stdout.reconfigure(encoding='utf-8')
            sys.stderr.reconfigure(encoding='utf-8')
        except Exception:
            pass

    parser = argparse.ArgumentParser(description='生成 MOEA/D 对比实验可视化')
    parser.add_argument('--input', type=str,
                       default=os.path.join('results', 'comparison_moead_aco_alns'),
                       help='输入结果目录')
    parser.add_argument('--output', type=str, default=None,
                       help='输出目录 (默认与输入相同)')
    parser.add_argument('--instances', type=str, default=None,
                       help='指定要绘制的实例 (逗号分隔, 默认全部)')
    args = parser.parse_args()

    input_dir = args.input
    output_dir = args.output or input_dir

    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    # 加载结果
    print(f"加载结果从: {input_dir}")
    try:
        results = load_results(input_dir)
    except Exception as e:
        print(f"❌ 错误: 无法加载结果 - {e}")
        return

    print(f"✓ 结果加载成功")

    # 解析指定实例
    instances = None
    if args.instances:
        instances = [inst.strip() for inst in args.instances.split(',')]

    # 生成图表
    print("\n生成 Pareto 前沿对比图...")
    plot_pareto_comparison(results, output_dir, instances)

    print("\n生成收敛曲线...")
    plot_convergence_comparison(results, output_dir)

    print("\n生成汇总表格...")
    generate_summary_table(results, output_dir)

    print(f"\n✅ 所有可视化已完成! 输出目录: {output_dir}")


if __name__ == '__main__':
    main()

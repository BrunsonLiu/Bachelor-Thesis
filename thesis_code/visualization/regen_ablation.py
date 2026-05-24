"""
消融实验 Pareto 对比图生成
直接从消融实验JSON的 algorithms 结构中读取数据
"""
import os, json, glob
import sys as _sys
_sys.stdout.reconfigure(encoding='utf-8')

from utils.result_visualizer import FONT_SIZES, ALGO_COLORS
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = FONT_SIZES['base'] - 2

SAVE_DIR = '../thesis_figures/ablation'

ALGO_ORDER = ['ACO-ALNS', 'MO-ACO', 'V3:Single-\u03c4+ALNS', 'V4:Single-\u03c4']
ALGO_LABELS = {
    'ACO-ALNS': 'ACO-ALNS(\u5b8c\u6574)',
    'MO-ACO': '\u53bb\u9664ALNS(MO-ACO)',
    'V3:Single-\u03c4+ALNS': '\u5355\u4fe1\u606f\u7d20+ALNS',
    'V4:Single-\u03c4': '\u5355\u4fe1\u606f\u7d20(\u65e0ALNS)',
}
ALGO_MARKERS = ['s', 'o', '^', 'D', 'x', 'p', '*', 'h']

RESULTS_DIR = os.path.join(os.path.dirname(__file__), '..', 'results', 'ablation')

SAVE_CONFIGS = [
    ('n100', '100', 'ablation_pareto_n100.png'),
]


def main():
    os.makedirs(SAVE_DIR, exist_ok=True)

    files = glob.glob(os.path.join(RESULTS_DIR, 'exp_prodhon_n*_*.json'))
    print(f'Found {len(files)} ablation JSON files')

    n_files = {}
    for fpath in files:
        basename = os.path.basename(fpath)
        parts = basename.split('_')
        n_part = parts[2]
        n_files[n_part] = fpath

    for n_key, title_n, save_name in SAVE_CONFIGS:
        fpath = n_files.get(n_key)
        if not fpath or not os.path.exists(fpath):
            print(f'Skip {n_key}: no JSON found')
            continue

        print(f'\n=== Generating ablation Pareto for {title_n} ===')

        with open(fpath, 'r', encoding='utf-8') as f:
            data = json.load(f)

        instance = data['instances'][0]
        algorithms = instance.get('algorithms', {})

        fig, ax = plt.subplots(figsize=(9, 6.5))
        has_data = False

        color_map = {
            'ACO-ALNS': '#d62728',
            'MO-ACO': '#1f77b4',
            'V3:Single-\u03c4+ALNS': '#2ca02c',
            'V4:Single-\u03c4': '#ff7f0e',
        }

        for algo_name in ALGO_ORDER:
            if algo_name not in algorithms:
                print(f'  Skip {algo_name}: not in JSON')
                continue

            runs = algorithms[algo_name]
            all_solutions = []
            for run in runs:
                for sol in run.get('solutions', []):
                    all_solutions.append({'f1': sol['f1'], 'f2': sol['f2']})

            if not all_solutions:
                print(f'  Skip {algo_name}: no solutions')
                continue

            all_solutions.sort(key=lambda s: (s['f1'], s['f2']))
            non_dominated = []
            best_f2 = float('inf')
            for sol in all_solutions:
                if sol['f2'] < best_f2:
                    non_dominated.append(sol)
                    best_f2 = sol['f2']

            unique = []
            seen = set()
            for sol in non_dominated:
                key = (round(sol['f1'], 4), round(sol['f2'], 4))
                if key not in seen:
                    unique.append(sol)
                    seen.add(key)

            if not unique:
                print(f'  Skip {algo_name}: no unique solutions')
                continue

            has_data = True
            f1s = [s['f1'] / 1000 for s in unique]
            f2s = [s['f2'] for s in unique]

            color = color_map.get(algo_name, '#888888')
            idx = ALGO_ORDER.index(algo_name)
            marker = ALGO_MARKERS[idx % len(ALGO_MARKERS)]
            label = ALGO_LABELS.get(algo_name, algo_name)

            print(f'  Plot {label}: {len(unique)} solutions, color={color}')

            ax.scatter(f1s, f2s, c=color, marker=marker, s=70, alpha=0.85,
                       edgecolors='black', linewidths=0.4,
                       label=f'{label} ({len(unique)})', zorder=3)
            ax.plot(f1s, f2s, c=color, linewidth=1.8, alpha=0.55,
                    linestyle='-', zorder=2)

        if not has_data:
            print(f'  No data for {title_n}, skip')
            plt.close()
            continue

        ax.set_xlabel('\u603b\u98de\u884c\u8ddd\u79bb $f_1$ (km)', fontsize=FONT_SIZES['label'])
        ax.set_ylabel('\u5de1\u68c0\u5b8c\u6210\u65f6\u95f4 $f_2$ / $C_{max}$ (min)', fontsize=FONT_SIZES['label'])
        ax.set_title(f'\u6d88\u878d\u5b9e\u9a8c Pareto \u524d\u6cbf\u5bf9\u6bd4 ({title_n})',
                     fontsize=FONT_SIZES['title'], fontweight='bold')
        ax.legend(fontsize=FONT_SIZES['legend'], loc='upper right', framealpha=0.95)
        ax.grid(True, alpha=0.25, linestyle='--', linewidth=0.5)
        ax.tick_params(axis='both', which='major', labelsize=FONT_SIZES['tick'])
        plt.tight_layout()

        save_path = os.path.join(SAVE_DIR, save_name)
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
        print(f'Saved: {save_path}')
        plt.close()

    print('\n\u6d88\u878dPareto\u56fe\u751f\u6210\u5b8c\u6210')


if __name__ == '__main__':
    main()

"""生成论文5.6节表5-3和表5-4的精确数据（均值±标准差）"""
import json, sys, os
import numpy as np

sys.stdout.reconfigure(encoding='utf-8')

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "main_experiment")
LATEST_FILES = {
    "prodhon_n20": "exp_prodhon_n20_20260409_022911.json",
    "prodhon_n50": "exp_prodhon_n50_20260409_062452.json",
    "prodhon_n100": "exp_prodhon_n100_20260409_220927.json",
    "barreto_christ75": "exp_barreto_coordChrist75_20260409_014942.json",
    "barreto_or117": "exp_barreto_coordOr117_20260409_024727.json",
    "barreto_das88": "exp_barreto_coordDas88_20260409_034057.json",
    "barreto_gaspelle6": "exp_barreto_coordGaspelle6_20260409_113254.json",
}

ALGO_DISPLAY = {
    'ACO-ALNS': 'ACO-ALNS',
    'Improved-NSGA-II': '改进NSGA-II',
    'NSGA-II': 'NSGA-II',
    'SPEA2': 'SPEA2',
    'MOPSO': 'MOPSO',
    'MOEA/D': 'MOEA/D',
}

def load_json(fname):
    with open(os.path.join(RESULTS_DIR, fname), 'r', encoding='utf-8') as f:
        return json.load(f)

def get_group_stats_proper(data, skip_moaco=True):
    """
    正确统计方法：先在每个实例内算5-seed均值，再跨实例求均值和标准差
    这样标准差反映的是实例间的变异，而非seed间的变异
    """
    instances = data.get('instances', [])
    
    # Step 1: per-instance means
    inst_means = {}  # {algo: [instance_mean1, instance_mean2, ...]}
    
    for inst in instances:
        for algo_name, algo_runs in inst.get('algorithms', {}).items():
            if skip_moaco and algo_name == 'MO-ACO':
                continue
            if not algo_runs:
                continue
            
            hvs, f1s, f2s = [], [], []
            for run in algo_runs:
                if run is None:
                    continue
                hv = run.get('hv')
                f1 = run.get('best_f1')
                f2 = run.get('best_f2')
                if hv is not None and f1 is not None and f1 != float('inf') and f2 != float('inf'):
                    hvs.append(hv)
                    f1s.append(f1)
                    f2s.append(f2)
            
            if hvs:
                inst_means.setdefault(algo_name, {'f1s': [], 'f2s': [], 'hvs': []})
                inst_means[algo_name]['f1s'].append(np.mean(f1s))
                inst_means[algo_name]['f2s'].append(np.mean(f2s))
                inst_means[algo_name]['hvs'].append(np.mean(hvs))
    
    # Step 2: cross-instance mean ± std
    results = {}
    for algo, vals in inst_means.items():
        results[algo] = {
            'f1_mean': np.mean(vals['f1s']) / 1000,
            'f1_std': np.std(vals['f1s']) / 1000,
            'f2_mean': np.mean(vals['f2s']),
            'f2_std': np.std(vals['f2s']),
            'hv_mean': np.mean(vals['hvs']) / 1e6,
            'hv_std': np.std(vals['hvs']) / 1e6,
            'n_instances': len(vals['f1s']),
        }
    
    return results

def format_row(r):
    """格式化一行：均值±标准差"""
    return f"{r['f1_mean']:.2f}±{r['f1_std']:.2f} | {r['f2_mean']:.2f}±{r['f2_std']:.2f} | {r['hv_mean']:.2f}±{r['hv_std']:.2f}"

def main():
    # === Prodhon ===
    print("=" * 100)
    print("表5-3 Prodhon 数据集算法对比（均值±标准差）")
    print("=" * 100)
    
    algo_order = ['ACO-ALNS', '改进NSGA-II', 'NSGA-II', 'SPEA2', 'MOPSO', 'MOEA/D']
    algo_key_map = {'改进NSGA-II': 'Improved-NSGA-II'}
    
    for dataset_label, fname_key in [("Prodhon n=20", "prodhon_n20"), 
                                       ("Prodhon n=50", "prodhon_n50"),
                                       ("Prodhon n=100", "prodhon_n100")]:
        data = load_json(LATEST_FILES[fname_key])
        stats = get_group_stats_proper(data)
        
        print(f"\n  {dataset_label} ({list(stats.values())[0]['n_instances'] if stats else 0}个实例):")
        print(f"  {'算法':<16s} {'f1(km)':>16s} {'Cmax(min)':>16s} {'HV(M)':>16s}")
        print(f"  {'─'*66}")
        
        for algo_display in algo_order:
            algo_key = algo_key_map.get(algo_display, algo_display)
            if algo_key in stats:
                r = stats[algo_key]
                bold = "**" if algo_display == 'ACO-ALNS' else ""
                print(f"  {bold}{algo_display:<16s}{bold} {r['f1_mean']:.2f}±{r['f1_std']:.2f}  | {r['f2_mean']:.2f}±{r['f2_std']:.2f}  | {r['hv_mean']:.2f}±{r['hv_std']:.2f}")
    
    # === Barreto (per-instance 5-seed stats, NOT cross-instance) ===
    print(f"\n{'='*100}")
    print("表5-4 Barreto 数据集算法对比（5次运行均值±标准差）")
    print("=" * 100)
    
    for bname, bkey in [("Christ75", "barreto_christ75"), ("Or117", "barreto_or117"), 
                          ("Das88", "barreto_das88"), ("Gaspelle6", "barreto_gaspelle6")]:
        data = load_json(LATEST_FILES[bkey])
        inst = data['instances'][0]  # each Barreto JSON has exactly 1 instance
        
        print(f"\n  {bname} ({inst.get('instance_name', '?')}):")
        print(f"  {'算法':<16s} {'f1(km)':>16s} {'Cmax(min)':>16s} {'HV(M)':>16s}")
        print(f"  {'─'*66}")
        
        for algo_display in algo_order:
            algo_key = algo_key_map.get(algo_display, algo_display)
            runs = inst.get('algorithms', {}).get(algo_key, [])
            if not runs:
                continue
            hvs, f1s, f2s = [], [], []
            for run in runs:
                if run is None: continue
                hv = run.get('hv')
                f1 = run.get('best_f1')
                f2 = run.get('best_f2')
                if hv is not None and f1 is not None and f1 != float('inf') and f2 != float('inf'):
                    hvs.append(hv); f1s.append(f1); f2s.append(f2)
            if hvs:
                f1m, f1s_val = np.mean(f1s)/1000, np.std(f1s)/1000
                f2m, f2s_val = np.mean(f2s), np.std(f2s)
                hmm, hms = np.mean(hvs)/1e6, np.std(hvs)/1e6
                bold = "**" if algo_display == 'ACO-ALNS' else ""
                print(f"  {bold}{algo_display:<16s}{bold} {f1m:.2f}±{f1s_val:.2f}  | {f2m:.2f}±{f2s_val:.2f}  | {hmm:.2f}±{hms:.2f}")
    
    # === Also output: per-instance table (for detailed analysis) ===
    print(f"\n{'='*100}")
    print("补充：各Prodhon实例单独数据（论文可选放附录）")
    print("=" * 100)
    
    for fname_key in ["prodhon_n20", "prodhon_n50", "prodhon_n100"]:
        data = load_json(LATEST_FILES[fname_key])
        for inst in data['instances']:
            name = inst.get('instance_name', '?')
            print(f"\n  {name}:")
            for algo_display in algo_order:
                algo_key = algo_key_map.get(algo_display, algo_display)
                runs = inst.get('algorithms', {}).get(algo_key, [])
                if not runs:
                    continue
                hvs, f1s, f2s = [], [], []
                for run in runs:
                    if run is None: continue
                    hv = run.get('hv')
                    f1 = run.get('best_f1')
                    f2 = run.get('best_f2')
                    if hv is not None and f1 is not None and f1 != float('inf'):
                        hvs.append(hv); f1s.append(f1); f2s.append(f2)
                if hvs:
                    print(f"    {algo_display:<22s}  f1={np.mean(f1s)/1000:.2f}±{np.std(f1s)/1000:.2f}  f2={np.mean(f2s):.2f}±{np.std(f2s):.2f}  HV={np.mean(hvs)/1e6:.2f}±{np.std(hvs)/1e6:.2f}")

if __name__ == '__main__':
    main()

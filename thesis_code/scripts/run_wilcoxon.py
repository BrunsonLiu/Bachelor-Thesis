"""对22个实例的HV数据做Wilcoxon符号秩检验"""
import scripts  # noqa: F401 — sets up sys.path for thesis_code imports
import json, sys, os
import numpy as np
from scipy.stats import wilcoxon

sys.stdout.reconfigure(encoding='utf-8')

RESULTS_DIR = os.path.join("results", "main_experiment")
LATEST_FILES = {
    "prodhon_n20": "exp_prodhon_n20_20260409_022911.json",
    "prodhon_n50": "exp_prodhon_n50_20260409_062452.json",
    "prodhon_n100": "exp_prodhon_n100_20260409_220927.json",
    "barreto_christ75": "exp_barreto_coordChrist75_20260409_014942.json",
    "barreto_or117": "exp_barreto_coordOr117_20260409_024727.json",
    "barreto_das88": "exp_barreto_coordDas88_20260409_034057.json",
    "barreto_gaspelle6": "exp_barreto_coordGaspelle6_20260409_113254.json",
}

ALGO_ORDER = ['ACO-ALNS', 'Improved-NSGA-II', 'NSGA-II', 'SPEA2', 'MOPSO', 'MOEA/D']

def load_json(fname):
    with open(os.path.join(RESULTS_DIR, fname), 'r', encoding='utf-8') as f:
        return json.load(f)

def extract_per_instance_hvs(data, skip_moaco=True):
    """提取每个实例每个算法的5-seed HV列表"""
    results = []
    for inst in data.get('instances', []):
        inst_name = inst.get('instance_name', '?')
        inst_hvs = {}
        for algo_name in ALGO_ORDER:
            if skip_moaco and algo_name == 'MO-ACO':
                continue
            algo_runs = inst.get('algorithms', {}).get(algo_name, [])
            hvs = []
            for run in algo_runs:
                if run is None:
                    continue
                hv = run.get('hv')
                if hv is not None:
                    hvs.append(hv)
            inst_hvs[algo_name] = hvs
        results.append((inst_name, inst_hvs))
    return results

def main():
    # 收集全部22个实例
    all_instances = []
    
    for fname_key in ["prodhon_n20", "prodhon_n50", "prodhon_n100"]:
        data = load_json(LATEST_FILES[fname_key])
        instances = extract_per_instance_hvs(data)
        all_instances.extend(instances)
    
    for bname, bkey in [("Christ75", "barreto_christ75"), ("Or117", "barreto_or117"),
                         ("Das88", "barreto_das88"), ("Gaspelle6", "barreto_gaspelle6")]:
        data = load_json(LATEST_FILES[bkey])
        instances = extract_per_instance_hvs(data)
        all_instances.extend(instances)
    
    print(f"共收集 {len(all_instances)} 个实例\n")
    
    # 打印每个实例每个算法的HV均值
    print("=" * 100)
    print("各实例HV均值（×10⁶）")
    print("=" * 100)
    header = f"{'实例':<25s}" + "".join(f"{a:<18s}" for a in ALGO_ORDER)
    print(header)
    print("-" * len(header))
    
    for inst_name, inst_hvs in all_instances:
        row = f"{inst_name:<25s}"
        for algo in ALGO_ORDER:
            hvs = inst_hvs.get(algo, [])
            if hvs:
                row += f"{np.mean(hvs)/1e6:<18.3f}"
            else:
                row += f"{'N/A':<18s}"
        print(row)
    
    print(f"\n{'='*100}")
    print("Wilcoxon符号秩检验（α=0.05）")
    print("=" * 100)
    print("方法：对每个实例，取5-seed HV均值作为该实例的代表值，")
    print("然后对22个实例的HV均值做配对Wilcoxon检验\n")
    
    baseline = 'ACO-ALNS'
    comparators = [a for a in ALGO_ORDER if a != baseline]
    
    for comp in comparators:
        # 收集配对数据
        baseline_hvs = []
        comp_hvs = []
        skipped = 0
        for inst_name, inst_hvs in all_instances:
            b_hvs = inst_hvs.get(baseline, [])
            c_hvs = inst_hvs.get(comp, [])
            if b_hvs and c_hvs:
                baseline_hvs.append(np.mean(b_hvs))
                comp_hvs.append(np.mean(c_hvs))
            else:
                skipped += 1
        
        baseline_hvs = np.array(baseline_hvs)
        comp_hvs = np.array(comp_hvs)
        n = len(baseline_hvs)
        
        # 统计胜负
        wins = np.sum(baseline_hvs > comp_hvs)
        losses = np.sum(baseline_hvs < comp_hvs)
        ties_count = np.sum(baseline_hvs == comp_hvs)
        
        # Wilcoxon检验
        try:
            diff = baseline_hvs - comp_hvs
            # 检查是否所有差值相同（会导致检验失败）
            if np.all(diff == 0):
                stat, pval = 0.0, 1.0
            else:
                stat, pval = wilcoxon(baseline_hvs, comp_hvs, alternative='greater')
            sig = "***" if pval < 0.001 else "**" if pval < 0.01 else "*" if pval < 0.05 else "ns"
        except Exception as e:
            stat, pval = float('nan'), float('nan')
            sig = f"err:{e}"
        
        print(f"  {baseline} vs {comp}:")
        print(f"    实例数={n}, 胜={wins}, 负={losses}, 平={ties_count}")
        print(f"    Wilcoxon stat={stat:.4f}, p={pval:.6f} {sig}")
        print(f"    ACO-ALNS HV均值={np.mean(baseline_hvs)/1e6:.3f}M, {comp} HV均值={np.mean(comp_hvs)/1e6:.3f}M")
        print()
    
    # 也用5-seed逐一做per-seed配对检验（更严格）
    print(f"\n{'='*100}")
    print("更严格检验：per-seed配对Wilcoxon（每个实例5个seed逐一配对，22×5=110对）")
    print("=" * 100)
    
    for comp in comparators:
        baseline_all = []
        comp_all = []
        for inst_name, inst_hvs in all_instances:
            b_hvs = inst_hvs.get(baseline, [])
            c_hvs = inst_hvs.get(comp, [])
            # 逐seed配对
            for b, c in zip(b_hvs, c_hvs):
                baseline_all.append(b)
                comp_all.append(c)
        
        baseline_all = np.array(baseline_all)
        comp_all = np.array(comp_all)
        
        wins = np.sum(baseline_all > comp_all)
        losses = np.sum(baseline_all < comp_all)
        ties_count = np.sum(baseline_all == comp_all)
        
        try:
            stat, pval = wilcoxon(baseline_all, comp_all, alternative='greater')
            sig = "***" if pval < 0.001 else "**" if pval < 0.01 else "*" if pval < 0.05 else "ns"
        except Exception as e:
            stat, pval = float('nan'), float('nan')
            sig = f"err:{e}"
        
        print(f"  {baseline} vs {comp}:")
        print(f"    配对数={len(baseline_all)}, 胜={wins}, 负={losses}, 平={ties_count}")
        print(f"    Wilcoxon stat={stat:.4f}, p={pval:.6e} {sig}")
        print()

if __name__ == '__main__':
    main()

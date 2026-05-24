"""
ILP精确求解 - Prodhon n=20 实例
每个实例独立时间限制: 3600s
实例: coord20-5-1.dat, coord20-5-2.dat 各跑3600s
无需seed（精确求解器是确定性的）

【时间安排】
每个实例内部：
- 第一阶段 10个机场组合 × 300s = 3000s
- 第二阶段 600s 用于ε-约束生成Pareto
- 每个实例总耗时 ≈ 3600s
"""
import scripts  # noqa: F401 — sets up sys.path for thesis_code imports
import os
import json
import time
import numpy as np

from utils.prodhon_loader import load_prodhon_instance, PRODHON_DIR
from algorithm.ilp_solver import ILPExactSolver
from utils.problem import LRPSolution
from config import PRODHON_K_MAP

# 每个实例独立 3600s
TIME_LIMIT_PER_INSTANCE = 3600
N_PARETO_POINTS = 15
MIP_GAP = 0.001  # 尽可能压小gap


def run_ilp_instance(filepath, instance_name, k):
    import sys as _sys
    _sys.stdout.reconfigure(encoding='utf-8')
    print(f"\n{'='*70}")
    print(f"Loading instance: {instance_name} (K={k})")
    print(f"每个实例独立时间限制: {TIME_LIMIT_PER_INSTANCE}s")
    print(f"{'='*70}")

    prob = load_prodhon_instance(filepath)
    print(f"Loaded: n_tasks={prob.n_tasks}, n_airports={prob.n_airports}")

    solver = ILPExactSolver(
        problem=prob,
        n_airports_open=k,
        time_limit=TIME_LIMIT_PER_INSTANCE,  # 每个实例自己3600
        mip_gap=MIP_GAP,
        n_pareto_points=N_PARETO_POINTS,
    )

    t0 = time.time()
    pareto = solver.solve()
    elapsed = time.time() - t0

    solutions_data = []
    for i, sol in enumerate(sorted(pareto, key=lambda x: x.objectives[0])):
        all_tasks = set()
        for trips in sol.routes.values():
            for trip in trips:
                all_tasks.update(trip)

        routes_serialized = {}
        for aid, trips in sol.routes.items():
            routes_serialized[str(aid)] = [list(trip) for trip in trips]

        solutions_data.append({
            "rank": i + 1,
            "f1_m": round(sol.objectives[0], 2),
            "f1_km": round(sol.objectives[0] / 1000, 4),
            "f2_min": round(sol.objectives[1], 4),
            "airports": sorted(sol.open_airports),
            "coverage": len(all_tasks),
            "feasible": len(all_tasks) == prob.n_tasks and prob.is_solution_feasible(sol),
            "routes": routes_serialized,
        })

    result = {
        "instance": instance_name,
        "n_tasks": prob.n_tasks,
        "n_airports": prob.n_airports,
        "K": k,
        "time_limit_per_instance": TIME_LIMIT_PER_INSTANCE,
        "elapsed_s": round(elapsed, 2),
        "time_exhausted": elapsed >= TIME_LIMIT_PER_INSTANCE * 0.98,
        "n_nodes_explored": solver.nodes_explored,
        "n_nodes_pruned": solver.pruned_nodes,
        "n_raw_solutions": len(solver.all_solutions),
        "n_pareto": len(pareto),
        "solutions": solutions_data,
    }

    print(f"\n--- Summary for {instance_name} ---")
    print(f"  Time: {elapsed:.1f}s / {TIME_LIMIT_PER_INSTANCE}s {'(EXHAUSTED)' if result['time_exhausted'] else ''}")
    print(f"  Nodes: {solver.nodes_explored} explored, {solver.pruned_nodes} pruned")
    print(f"  Raw solutions: {len(solver.all_solutions)}, Pareto: {len(pareto)}")
    if pareto:
        feasible = [s for s in solutions_data if s["feasible"]]
        print(f"  Feasible Pareto solutions: {len(feasible)}")
        if feasible:
            best_dist = min(feasible, key=lambda s: s["f1_m"])
            best_cmax = min(feasible, key=lambda s: s["f2_min"])
            print(f"  Best f1: {best_dist['f1_km']:.4f} km (C_max={best_dist['f2_min']:.2f} min)")
            print(f"  Best f2: {best_cmax['f2_min']:.4f} min (Dist={best_cmax['f1_km']:.4f} km)")

    return result


def main():
    instances = [
        ("coord20-5-1.dat", 20),
        ("coord20-5-2.dat", 20),
    ]

    all_results = {}

    for filename, n in instances:
        filepath = os.path.join(PRODHON_DIR, filename)
        if not os.path.exists(filepath):
            print(f"ERROR: File not found: {filepath}")
            continue

        k = PRODHON_K_MAP[n]
        instance_name = f"prodhon_{filename.replace('.dat', '')}"
        result = run_ilp_instance(filepath, instance_name, k)
        all_results[instance_name] = result

    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "ilp")
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, f"ilp_prodhon_n20_{int(time.time())}.json")

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*70}")
    print(f"All results saved to: {output_file}")
    print(f"{'='*70}")

    print(f"\n{'='*70}")
    print(f"COMBINED SUMMARY TABLE")
    print(f"{'='*70}")
    print(f"{'Instance':<35} {'Time':>8} {'Nodes':>8} {'Pareto':>8} {'Best f1(km)':>12} {'Best f2(min)':>12}")
    print("-" * 90)
    for name, res in all_results.items():
        feasible = [s for s in res["solutions"] if s["feasible"]]
        if feasible:
            bd = min(feasible, key=lambda s: s["f1_m"])
            bc = min(feasible, key=lambda s: s["f2_min"])
            print(f"{name:<35} {res['elapsed_s']:>7.1f}s {res['n_nodes_explored']:>8} {res['n_pareto']:>8} "
                  f"{bd['f1_km']:>12.4f} {bc['f2_min']:>12.4f}")
        else:
            print(f"{name:<35} {res['elapsed_s']:>7.1f}s {res['n_nodes_explored']:>8} {res['n_pareto']:>8} "
                  f"{'NO FEASIBLE':>12} {'NO FEASIBLE':>12}")


if __name__ == "__main__":
    main()

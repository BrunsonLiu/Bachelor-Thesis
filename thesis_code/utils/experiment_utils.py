"""
实验工具模块 — 结果序列化、保存、加载、统计
=============================================

所有实验脚本统一使用此模块处理结果保存，
确保 JSON 输出格式一致，包含完整的 Pareto 解信息。
"""

import json
import os
import sys
import time
from datetime import datetime
from typing import List, Dict, Optional, Any
from dataclasses import dataclass, field, asdict

import numpy as np


# ============================================================
# 数据结构
# ============================================================

@dataclass
class ParetoSolutionRecord:
    """单个 Pareto 解的完整记录（可直接序列化为 JSON）"""
    f1: float                          # 总飞行距离 (m)
    f2: float                          # C_max (min)
    feasible: bool                     # 是否可行
    n_trips: int                       # 总起飞次数
    open_airports: List[int]           # 开启的机场 ID 列表
    routes: Dict[str, List[List[int]]] # 机场ID -> [trip1, trip2, ...]
    task_allocation: Dict[str, int] = field(default_factory=dict)  # 任务点 -> 机场ID

    def to_dict(self) -> Dict:
        return {
            'f1': self.f1,
            'f2': self.f2,
            'feasible': self.feasible,
            'n_trips': self.n_trips,
            'open_airports': self.open_airports,
            'task_allocation': self.task_allocation,
            'routes': self.routes,
        }


@dataclass
class SingleRunRecord:
    """单次运行结果"""
    algorithm: str              # 算法名称
    run_id: int                 # 运行编号
    seed: int                   # 随机种子
    runtime: float              # 运行耗时 (s)
    n_pareto: int               # Pareto 解数量
    best_f1: float              # Pareto 前沿最优距离
    best_f2: float              # Pareto 前沿最优 C_max
    best_f1_f2: float           # 最优距离解的 C_max（用于分析 trade-off）
    best_f2_f1: float           # 最优 C_max 解的距离
    all_feasible: bool          # 是否全部可行
    hv: float = -1.0            # 超体积指标 (Hypervolume, -1 表示未计算)
    solutions: List[ParetoSolutionRecord] = field(default_factory=list)  # 完整 Pareto 解
    gen_log: List = field(default_factory=list)      # 收敛日志 [(gen, elapsed, n_arch, hv, best_dist, best_cmax), ...]
    alns_stats: Optional[Dict] = None                # ALNS 自适应统计

    def to_dict(self) -> Dict:
        return {
            'algorithm': self.algorithm,
            'run_id': self.run_id,
            'seed': self.seed,
            'runtime': self.runtime,
            'n_pareto': self.n_pareto,
            'best_f1': self.best_f1,
            'best_f2': self.best_f2,
            'best_f1_f2': self.best_f1_f2,
            'best_f2_f1': self.best_f2_f1,
            'all_feasible': self.all_feasible,
            'hv': self.hv,
            'solutions': [s.to_dict() for s in self.solutions],
            'gen_log': self.gen_log,
            'alns_stats': self.alns_stats,
        }


@dataclass
class InstanceRecord:
    """单个实验实例（某个数据集 + 某个 K 值）的所有结果"""
    instance_name: str          # 实例名 (e.g. "Prodhon_coord50-5-1_K3")
    dataset_source: str         # 'prodhon' | 'changzhou'
    n_tasks: int                # 任务点数
    n_airports: int             # 候选机场数
    K: int                      # 开启机场数
    time_limit: float           # 每次运行时间限制 (s)
    algorithms: Dict[str, List[SingleRunRecord]] = field(default_factory=dict)

    def add_run(self, algorithm: str, record: SingleRunRecord):
        if algorithm not in self.algorithms:
            self.algorithms[algorithm] = []
        self.algorithms[algorithm].append(record)

    def get_summary(self) -> Dict[str, Any]:
        """生成统计摘要"""
        summary = {
            'instance_name': self.instance_name,
            'dataset_source': self.dataset_source,
            'n_tasks': self.n_tasks,
            'n_airports': self.n_airports,
            'K': self.K,
            'time_limit': self.time_limit,
            'algorithms': {}
        }
        for algo, runs in self.algorithms.items():
            if not runs:
                continue
            f1s = [r.best_f1 for r in runs if r.best_f1 < float('inf')]
            f2s = [r.best_f2 for r in runs if r.best_f2 < float('inf')]
            hvs = [r.hv for r in runs if r.hv >= 0]
            runtimes = [r.runtime for r in runs]
            paretos = [r.n_pareto for r in runs]

            summary['algorithms'][algo] = {
                'n_runs': len(runs),
                'f1_mean': float(np.mean(f1s)) if f1s else None,
                'f1_std': float(np.std(f1s)) if f1s else None,
                'f1_best': float(np.min(f1s)) if f1s else None,
                'f1_worst': float(np.max(f1s)) if f1s else None,
                'f2_mean': float(np.mean(f2s)) if f2s else None,
                'f2_std': float(np.std(f2s)) if f2s else None,
                'f2_best': float(np.min(f2s)) if f2s else None,
                'f2_worst': float(np.max(f2s)) if f2s else None,
                'hv_mean': float(np.mean(hvs)) if hvs else None,
                'hv_std': float(np.std(hvs)) if len(hvs) > 1 else None,
                'hv_best': float(np.max(hvs)) if hvs else None,
                'runtime_mean': float(np.mean(runtimes)),
                'pareto_mean': float(np.mean(paretos)),
                'feasible_count': sum(1 for r in runs if r.all_feasible),
            }
        return summary

    def to_dict(self) -> Dict:
        d = {
            'instance_name': self.instance_name,
            'dataset_source': self.dataset_source,
            'n_tasks': self.n_tasks,
            'n_airports': self.n_airports,
            'K': self.K,
            'time_limit': self.time_limit,
            'algorithms': {}
        }
        for algo, runs in self.algorithms.items():
            d['algorithms'][algo] = [r.to_dict() for r in runs]
        d['summary'] = self.get_summary()
        return d


# ============================================================
# HV 计算工具 — 所有算法共用
# ============================================================

def compute_hypervolume(solutions: list, ref: tuple) -> float:
    """计算超体积指标 (Hypervolume Indicator)

    使用梯形法则计算 Pareto 前沿相对于参考点 ref 所支配的双目标空间面积。
    所有可行解必须优于 ref 点（f1 < ref[0] 且 f2 < ref[1]）。

    Args:
        solutions: LRPSolution 列表（Pareto 前沿）
        ref: 参考点 (ref_f1, ref_f2)

    Returns:
        HV 值（面积），越大越好
    """
    if not solutions:
        return 0.0

    # 提取非支配解（按 f1 排序，确保 f2 单调递减）
    nd = []
    best_f2 = float('inf')
    for s in sorted(solutions, key=lambda x: x.objectives[0]):
        if s.objectives[0] < ref[0] and s.objectives[1] < ref[1]:
            if s.objectives[1] < best_f2:
                nd.append(s)
                best_f2 = s.objectives[1]

    if not nd:
        return 0.0

    r1, r2 = ref

    # 标准 HV 计算（2D Lebesgue 测度）
    # 每个解 i 贡献矩形：宽 = f1_{i+1} - f1_i, 高 = r2 - f2_i
    # 最后一个解：宽 = r1 - f1_last, 高 = r2 - f2_last
    total = 0.0
    for i, s in enumerate(nd):
        h = r2 - s.objectives[1]
        if h <= 0:
            continue
        w = nd[i + 1].objectives[0] if i + 1 < len(nd) else r1
        w -= s.objectives[0]
        if w > 0:
            total += w * h

    return total


# ============================================================
# 解序列化 — 从 LRPSolution 转为 ParetoSolutionRecord
# ============================================================

def serialize_solution(sol: 'LRPSolution', problem: 'LRPProblem') -> ParetoSolutionRecord:
    """将 LRPSolution 序列化为可保存的记录

    Args:
        sol: LRPSolution 实例
        problem: LRPProblem 实例（用于可行性检查）
    """
    feasible = problem.is_solution_feasible(sol)
    n_trips = sum(len(trips) for trips in sol.routes.values())

    # task_allocation: {str(task_id): airport_id}
    task_alloc = {str(k): int(v) for k, v in sol.task_allocation.items()}

    # routes: {str(airport_id): [[task1, task2], ...]}
    routes = {}
    for aid, trips in sol.routes.items():
        routes[str(aid)] = trips

    return ParetoSolutionRecord(
        f1=sol.objectives.f1,
        f2=sol.objectives.f2,
        feasible=feasible,
        n_trips=n_trips,
        open_airports=sorted(sol.open_airports),
        task_allocation=task_alloc,
        routes=routes,
    )


# ============================================================
# 结果保存
# ============================================================

def save_experiment_results(
    instances: List[InstanceRecord],
    output_dir: str = 'results',
    prefix: str = 'experiment',
    extra_meta: Optional[Dict] = None,
) -> str:
    """保存完整实验结果到 JSON

    Args:
        instances: 所有实验实例的结果列表
        output_dir: 输出目录
        prefix: 文件名前缀
        extra_meta: 额外元数据（如参数配置）

    Returns:
        保存的文件绝对路径
    """
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    filename = f'{prefix}_{timestamp}.json'
    filepath = os.path.join(output_dir, filename)

    data = {
        'timestamp': timestamp,
        'model': 'bi-objective LRP (f1=total_distance[m], f2=C_max[min])',
        'n_instances': len(instances),
        'meta': extra_meta or {},
        'instances': [inst.to_dict() for inst in instances],
    }

    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=str)

    abs_path = os.path.abspath(filepath)
    print(f"\n[save] 结果已保存: {abs_path}")
    return abs_path


# ============================================================
# 结果加载
# ============================================================

def load_experiment_results(filepath: str) -> Dict:
    """加载实验结果 JSON

    Returns:
        完整的 JSON 字典
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


def get_latest_result(output_dir: str = 'results', prefix: str = 'experiment') -> Optional[str]:
    """获取最新保存的结果文件路径"""
    if not os.path.exists(output_dir):
        return None
    matches = [f for f in os.listdir(output_dir)
               if f.startswith(prefix) and f.endswith('.json')]
    if not matches:
        return None
    matches.sort(reverse=True)
    return os.path.join(output_dir, matches[0])


# ============================================================
# 结果打印
# ============================================================

def print_instance_summary(record: InstanceRecord):
    """打印单个实例的结果摘要 — 含 best/worst/mean±std/HV"""
    summary = record.get_summary()
    print(f"\n{'='*110}")
    print(f"  {summary['instance_name']}  (n={summary['n_tasks']}, airports={summary['n_airports']}, K={summary['K']})")
    print(f"{'='*110}")
    print(f"  {'算法':<18s} {'f1最佳(km)':<12s} {'f1最差(km)':<12s} {'f1均值±σ':<14s} "
          f"{'f2最佳':<10s} {'f2最差':<10s} {'f2均值±σ':<14s} {'HV(x1e6)':<10s}")
    print(f"  {'-'*18} {'-'*12} {'-'*12} {'-'*14} {'-'*10} {'-'*10} {'-'*14} {'-'*10}")

    for algo, stats in sorted(summary['algorithms'].items()):
        if stats['f1_best'] is None:
            print(f"  {algo:<18s} {'N/A':<12s} {'N/A':<12s} {'N/A':<14s}")
            continue
        f1_best = f"{stats['f1_best']/1000:.2f}"
        f1_worst = f"{stats['f1_worst']/1000:.2f}"
        f1_mean = f"{stats['f1_mean']/1000:.2f}±{stats['f1_std']/1000:.2f}"
        f2_best = f"{stats['f2_best']:.2f}"
        f2_worst = f"{stats['f2_worst']:.2f}"
        f2_mean = f"{stats['f2_mean']:.2f}±{stats['f2_std']:.2f}"
        hv = f"{stats['hv_mean']/1e6:.2f}" if stats.get('hv_mean') else 'N/A'
        print(f"  {algo:<18s} {f1_best:<12s} {f1_worst:<12s} {f1_mean:<14s} "
              f"{f2_best:<10s} {f2_worst:<10s} {f2_mean:<14s} {hv:<10s}")


def print_all_summaries(instances: List[InstanceRecord]):
    """打印所有实例的结果摘要"""
    for inst in instances:
        print_instance_summary(inst)


def analyze_solution_feasibility(
    sol_dict: Dict,
    problem: 'LRPProblem',
    verbose: bool = True,
) -> Dict[str, Any]:
    """分析单个Pareto解的约束违例情况（工程化调试工具）

    Args:
        sol_dict: 从JSON加载的解字典（含 f1, f2, routes, task_allocation, open_airports）
        problem: LRPProblem 实例
        verbose: 是否打印详细报告

    Returns:
        分析结果字典，包含各约束的检查结果
    """
    from utils.problem import LRPSolution, Objectives

    # 解析routes: JSON中 key 为 str
    routes = {int(k): v for k, v in sol_dict['routes'].items()}
    open_airports = sol_dict['open_airports']
    task_alloc = {int(k): v for k, v in sol_dict['task_allocation'].items()}
    dist = sol_dict['f1']
    cmax = sol_dict['f2']

    result = {
        'f1': dist,
        'f2': cmax,
        'open_airports': open_airports,
        'n_airports_open': len(open_airports),
        'n_trips': sum(len(trips) for trips in routes.values()),
        'coverage_ok': True,
        'missing_tasks': [],
        'battery_ok': True,
        'battery_violations': [],
        'time_window_ok': True,
        'total_completion_time': None,
        'feasible': True,
    }

    # ---- 约束1: 任务全覆盖 (3-1) ----
    covered = set()
    for aid, trips in routes.items():
        for trip in trips:
            covered.update(trip)
    missing = set(range(problem.n_tasks)) - covered
    if missing:
        result['coverage_ok'] = False
        result['feasible'] = False
    result['missing_tasks'] = sorted(missing)
    result['n_covered'] = len(covered)

    # ---- 约束2: 续航约束 (3-7) ----
    max_trip_time = 0.0
    for aid, trips in routes.items():
        for j, trip in enumerate(trips):
            if not trip:
                continue
            trip_time = problem.compute_trip_time(aid, trip)
            max_trip_time = max(max_trip_time, trip_time)
            if trip_time > problem.uavs[aid].max_flight_time:
                result['battery_ok'] = False
                result['feasible'] = False
                result['battery_violations'].append({
                    'airport': aid,
                    'trip_idx': j,
                    'trip_time': round(trip_time, 1),
                    'limit': problem.uavs[aid].max_flight_time,
                    'excess': round(trip_time - problem.uavs[aid].max_flight_time, 1),
                    'tasks': trip,
                })
    result['max_trip_time'] = round(max_trip_time, 1)

    # ---- 约束3: 时间窗口 ----
    lrpsol = LRPSolution(
        problem=problem,
        open_airports=set(open_airports),
        routes=routes,
        task_allocation=task_alloc,
        objectives=Objectives(dist, cmax),
    )
    total_time = problem.compute_total_completion_time(lrpsol)
    result['total_completion_time'] = round(total_time, 1)
    if total_time > problem.time_window:
        result['time_window_ok'] = False
        result['feasible'] = False
        result['time_excess'] = round(total_time - problem.time_window, 1)

    # ---- 打印报告 ----
    if verbose:
        print(f"\n  dist={dist:.0f}m, C_max={cmax:.1f}min, "
              f"机场={open_airports} ({len(open_airports)}个), "
              f"trips={result['n_trips']}")
        print(f"  任务覆盖: {len(covered)}/{problem.n_tasks}", end="")
        if missing:
            print(f" ❌ 缺失{len(missing)}个: {sorted(missing)}")
        else:
            print(" ✅")

        print(f"  续航约束: 最长trip={max_trip_time:.1f}min, 限制={problem.uavs[0].max_flight_time}min", end="")
        if result['battery_violations']:
            print(f" ❌ {len(result['battery_violations'])}个违例")
            for v in result['battery_violations']:
                tasks_str = str(v['tasks'])
                if len(tasks_str) > 40:
                    tasks_str = tasks_str[:40] + '...'
                print(f"    机场{v['airport']} trip#{v['trip_idx']}: "
                      f"{v['trip_time']}min > {v['limit']}min "
                      f"(超{v['excess']}min), 任务{tasks_str}")
        else:
            print(" ✅")

        print(f"  时间窗口: C_max={total_time:.1f}min, 限制={problem.time_window}min", end="")
        if not result['time_window_ok']:
            print(f" ❌ 超时{result.get('time_excess', 0)}min")
        else:
            print(" ✅")

        status = "✅ 可行" if result['feasible'] else "❌ 不可行"
        print(f"  结论: {status}")

    return result


def analyze_result_file(
    json_path: str,
    problem: 'LRPProblem',
    instance_idx: int = 0,
    algorithm: str = None,
    run_idx: int = 0,
) -> List[Dict[str, Any]]:
    """分析实验结果JSON文件中某个算法某次运行的所有Pareto解

    Args:
        json_path: 实验结果JSON文件路径
        problem: LRPProblem 实例
        instance_idx: 实例索引（默认0）
        algorithm: 算法名（如不指定则取第一个）
        run_idx: 运行索引（默认0）

    Returns:
        每个Pareto解的分析结果列表
    """
    data = load_experiment_results(json_path)
    inst = data['instances'][instance_idx]

    # 自动选择算法
    if algorithm is None:
        algorithm = list(inst['algorithms'].keys())[0]

    run = inst['algorithms'][algorithm][run_idx]
    solutions = run['solutions']

    print(f"{'='*70}")
    print(f"  实例: {inst['instance_name']}  "
          f"(n={inst['n_tasks']}, airports={inst['n_airports']}, K={inst['K']})")
    print(f"  算法: {algorithm}, Run #{run['run_id']}, seed={run['seed']}")
    print(f"  续航: {problem.uavs[0].max_flight_time}min, "
          f"时间窗: {problem.time_window}min")
    print(f"  Pareto解数: {len(solutions)}")
    print(f"{'='*70}")

    results = []
    for i, sol in enumerate(solutions):
        print(f"\n--- Pareto解 #{i+1} ---")
        r = analyze_solution_feasibility(sol, problem, verbose=True)
        results.append(r)

    # 汇总
    n_feasible = sum(1 for r in results if r['feasible'])
    print(f"\n{'='*70}")
    print(f"  汇总: {n_feasible}/{len(results)} 个解可行")
    if n_feasible < len(results):
        # 统计违例原因分布
        reasons = []
        for r in results:
            if not r['coverage_ok']:
                reasons.append('任务覆盖')
            if not r['battery_ok']:
                reasons.append(f"续航(超{r['battery_violations'][0]['excess']}min)" if r['battery_violations'] else '续航')
            if not r['time_window_ok']:
                reasons.append('时间窗口')
        from collections import Counter
        rc = Counter(reasons)
        print(f"  不可行原因: {dict(rc)}")
    print(f"{'='*70}")

    return results


def print_comparison_table(instances: List[InstanceRecord]):
    """打印跨实例对比表 — 含 best/worst/mean±std/HV"""
    print(f"\n{'='*130}")
    print(f"  对比汇总表  (f1=总飞行距离[km], f2=C_max[min], HV=超体积)")
    print(f"{'='*130}")
    print(f"  {'实例':<22s} {'算法':<18s} {'f1_best':>10s} {'f1_worst':>10s} {'f1_mean±σ':>14s} "
          f"{'f2_best':>10s} {'f2_worst':>10s} {'f2_mean±σ':>14s} {'HV':>12s}")
    print(f"  {'-'*22} {'-'*18} {'-'*10} {'-'*10} {'-'*14} {'-'*10} {'-'*10} {'-'*14} {'-'*12}")

    for inst in instances:
        summary = inst.get_summary()
        name = summary['instance_name']
        for algo, stats in sorted(summary['algorithms'].items()):
            if stats['f1_best'] is None:
                continue
            f1_best = f"{stats['f1_best']/1000:.2f}"
            f1_worst = f"{stats['f1_worst']/1000:.2f}"
            f1_mean = f"{stats['f1_mean']/1000:.2f}±{stats['f1_std']/1000:.2f}"
            f2_best = f"{stats['f2_best']:.2f}"
            f2_worst = f"{stats['f2_worst']:.2f}"
            f2_mean = f"{stats['f2_mean']:.2f}±{stats['f2_std']:.2f}"
            hv = f"{stats['hv_mean']/1e6:.2f}" if stats.get('hv_mean') else 'N/A'
            print(f"  {name:<22s} {algo:<18s} {f1_best:>10s} {f1_worst:>10s} {f1_mean:>14s} "
                  f"{f2_best:>10s} {f2_worst:>10s} {f2_mean:>14s} {hv:>12s}")


# ============================================================
# CLI入口: python -m utils.experiment_utils analyze <json_path>
# ============================================================

if __name__ == '__main__':
    import argparse
    import io

    # Windows 编码修复
    if sys.platform == 'win32':
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

    parser = argparse.ArgumentParser(description='实验结果分析工具')
    sub = parser.add_subparsers(dest='command')

    # analyze 子命令
    p_analyze = sub.add_parser('analyze', help='分析实验结果的约束违例情况')
    p_analyze.add_argument('json_path', nargs='?', default=None, help='实验结果JSON文件路径 (使用--latest时可省略)')
    p_analyze.add_argument('--instance', type=int, default=0, help='实例索引 (默认0)')
    p_analyze.add_argument('--algo', type=str, default=None, help='算法名 (默认第一个)')
    p_analyze.add_argument('--run', type=int, default=0, help='运行索引 (默认0)')
    p_analyze.add_argument('--latest', action='store_true', help='使用最新结果文件')

    args = parser.parse_args()

    if args.command == 'analyze':
        json_path = args.json_path
        if args.latest or json_path is None:
            json_path = get_latest_result() or ''
            if not json_path:
                print('错误: results/ 目录下没有实验结果文件')
                sys.exit(1)
            print(f'使用最新结果: {json_path}')

        # 自动推断数据集并加载问题
        data = load_experiment_results(json_path)
        inst = data['instances'][args.instance]
        dataset = inst['dataset_source']

        if dataset == 'changzhou':
            import re
            match = re.search(r'_n(\d+)_', inst['instance_name'])
            n = int(match.group(1)) if match else 80
            from utils.real_data_loader import build_lrp_from_n
            problem = build_lrp_from_n(n)
        elif dataset == 'prodhon':
            from utils.prodhon_loader import list_prodhon_instances, load_prodhon_instance
            import re
            match = re.search(r'n(\d+)', inst['instance_name'])
            size = int(match.group(1)) if match else 50
            instances_list = list_prodhon_instances(sizes=[size])
            problem = load_prodhon_instance(instances_list[0][0])
        else:
            print(f'错误: 未知数据集 {dataset}')
            sys.exit(1)

        analyze_result_file(
            json_path, problem,
            instance_idx=args.instance,
            algorithm=args.algo,
            run_idx=args.run,
        )
    else:
        parser.print_help()


# ============================================================
# 后处理：多次运行 Pareto 前沿合并
# ============================================================

def merge_pareto_front(
    json_path: str,
    instance_idx: int = 0,
    algorithm: str = None,
) -> List[Dict]:
    """合并同一实例同一算法多次独立运行的 Pareto 前沿

    执行三步累计处理：
    1. 合并解集合：将所有独立运行得到的 Pareto 解合并
    2. 全局非支配筛选：剔除被支配的解
    3. 解去重：移除目标值 (f1, f2) 完全相同的重复解

    Args:
        json_path: 实验结果 JSON 文件路径
        instance_idx: 实例索引（默认 0）
        algorithm: 算法名（如不指定则取第一个）

    Returns:
        合并后的全局非支配解列表，每个元素为 dict（含 f1, f2, feasible, ...）
    """
    data = load_experiment_results(json_path)
    inst = data['instances'][instance_idx]

    if algorithm is None:
        algorithm = list(inst['algorithms'].keys())[0]

    runs = inst['algorithms'][algorithm]
    if not runs:
        return []

    # ---- Step 1: 合并所有运行的可行解 ----
    all_solutions = []
    for run in runs:
        for sol in run['solutions']:
            if sol.get('feasible', False):
                all_solutions.append(sol)

    if not all_solutions:
        print(f"  [merge] {algorithm}: 无可行解，返回空集")
        return []

    n_before = len(all_solutions)
    print(f"  [merge] {algorithm}: 合并 {len(runs)} 次运行，共 {n_before} 个可行解")

    # ---- Step 2: 全局非支配筛选 ----
    # 按 f1 排序后，维护 f2 最小值，剔除被支配解
    all_solutions.sort(key=lambda s: (s['f1'], s['f2']))
    non_dominated = []
    best_f2 = float('inf')
    for sol in all_solutions:
        if sol['f2'] < best_f2:
            non_dominated.append(sol)
            best_f2 = sol['f2']

    n_after_nd = len(non_dominated)
    print(f"  [merge] 非支配筛选: {n_before} → {n_after_nd} (剔除 {n_before - n_after_nd} 个被支配解)")

    # ---- Step 3: 去重（目标值完全相同） ----
    unique = []
    seen = set()
    for sol in non_dominated:
        key = (round(sol['f1'], 4), round(sol['f2'], 4))
        if key not in seen:
            unique.append(sol)
            seen.add(key)

    n_final = len(unique)
    print(f"  [merge] 去重: {n_after_nd} → {n_final} (移除 {n_after_nd - n_final} 个重复解)")

    return unique


def merge_all_algorithms(
    json_path: str,
    instance_idx: int = 0,
) -> Dict[str, List[Dict]]:
    """对同一实例的所有算法分别执行 Pareto 前沿合并

    Args:
        json_path: 实验结果 JSON 文件路径
        instance_idx: 实例索引（默认 0）

    Returns:
        {算法名: 合并后的Pareto前沿列表}
    """
    data = load_experiment_results(json_path)
    inst = data['instances'][instance_idx]

    result = {}
    for algo in inst['algorithms']:
        print(f"\n--- {algo} ---")
        result[algo] = merge_pareto_front(json_path, instance_idx, algo)

    return result

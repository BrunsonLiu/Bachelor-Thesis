"""
Barreto LRP 数据集加载器
将 Barreto LRP benchmark 实例转换为 LRPProblem 对象

适配策略：
  - 保留原实例的空间拓扑核心信息（客户与设施的二维坐标）
  - 舍弃固废管理场景专属参数（车辆容量、设施容量、开放成本、原始需求量）
  - 沿用均匀分布规则并适配巡检场景需求内涵：巡检时间 U(5, 15) min
  - 新增巡检场景特有操作参数（续航、换电时间等，由 LRPProblem 处理）

数据格式（9段式，空行分隔）:
  Section 0: n_total, n_depots
  Section 1: depot coordinates (x, y, capacity_or_extra, opening_cost)
  Section 2: ALL coordinates (depots first, then customers) - 需取后n_customers个
  Section 3: vehicle capacity
  Section 4: depot capacities
  Section 5: customer demands - 不使用，巡检时间另行随机生成
  Section 6: opening costs
  Section 7: type flag
  Section 8: working days
"""
import numpy as np
import os
from typing import List, Dict, Tuple, Optional

from utils.problem import TaskPoint, CandidateAirport, LRPProblem


# Barreto 实例目录
BARRETO_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    '真实光伏数据分析', 'Instances_Barreto_LRP'
)


# 各实例的 K 值（开启机场数）和坐标缩放因子
# K值根据 n_depots 比例设定，与 Prodhon 类似比例
BARRETO_INSTANCE_CONFIG = {
    'coordChrist75':   {'k': 4, 'scale': 100},
    'coordOr117':      {'k': 6, 'scale': 1},   # 坐标已经很大(67~1361)，缩放因子1即可
    'coordDas88':      {'k': 4, 'scale': 100},  # 坐标范围小(70~123)，缩放100→7000~12300m
    'coordGaspelle6':  {'k': 2, 'scale': 100},  # 坐标20~70，缩放100→2000~7000m
}


def parse_barreto_file(filepath: str) -> dict:
    """
    解析 Barreto 9段式 .dat 文件

    Returns:
        dict with keys: n_total, n_depots, n_customers,
                        depot_coords, customer_coords,
                        vehicle_cap, depot_caps, demands, opening_costs
    """
    with open(filepath, 'r', encoding='utf-8', errors='replace') as f:
        lines = f.readlines()

    # 按空行分 section
    sections = []
    current = []
    for line in lines:
        s = line.strip()
        if s == '' and current:
            sections.append(current)
            current = []
        elif s:
            current.append(s)
    if current:
        sections.append(current)

    # Section 0: n_total, n_depots
    n_total = int(sections[0][0])
    n_depots = int(sections[0][1])
    n_customers = n_total - n_depots

    # Section 1: depot coordinates (可能包含额外列，只取x,y)
    depot_coords = []
    for line in sections[1]:
        parts = line.split()
        if len(parts) >= 2:
            depot_coords.append((float(parts[0]), float(parts[1])))

    # Section 2: ALL coordinates (depots + customers)
    # 关键：前 n_depots 个是 depot 坐标（与 Section 1 重复），后面才是客户
    all_coords = []
    for line in sections[2]:
        parts = line.split()
        if len(parts) >= 2:
            all_coords.append((float(parts[0]), float(parts[1])))

    # 取后 n_customers 个作为客户坐标
    if len(all_coords) > n_depots:
        customer_coords = all_coords[n_depots:]
    else:
        customer_coords = all_coords  # fallback

    # Section 3: vehicle capacity
    vehicle_cap = float(sections[3][0]) if sections[3] else 0

    # Section 4: depot capacities
    depot_caps = [float(x) for x in sections[4]] if len(sections) > 4 else []

    # Section 5: demands (不使用，但解析以供参考)
    demands = []
    if len(sections) > 5:
        for line in sections[5]:
            val = line.strip()
            if val:
                demands.append(float(val))
    # 取后 n_customers 个（前 n_depots 个是 depot 的 demand）
    if len(demands) > n_depots:
        customer_demands = demands[n_depots:]
    else:
        customer_demands = demands

    return {
        'n_total': n_total,
        'n_depots': n_depots,
        'n_customers': n_customers,
        'depot_coords': depot_coords,
        'customer_coords': customer_coords,
        'vehicle_cap': vehicle_cap,
        'depot_caps': depot_caps,
        'demands': customer_demands,  # 仅原始demand（不用于巡检时间）
    }


def load_barreto_instance(
    filepath: str,
    seed: int = 42,
    inspect_time_min: float = 5.0,
    inspect_time_max: float = 15.0,
    max_flight_time: float = 60.0,
    time_window: float = 540.0,
    coordinate_scale: float = None,
) -> LRPProblem:
    """
    加载 Barreto 数据集实例并转换为 LRPProblem

    Args:
        filepath: Barreto .dat 文件路径
        seed: 随机种子（用于生成巡检时间）
        inspect_time_min: 巡检时间下限（分钟）
        inspect_time_max: 巡检时间上限（分钟）
        max_flight_time: 无人机续航时间（分钟）
        time_window: 时间窗口（分钟）
        coordinate_scale: 坐标缩放因子（默认根据实例自动选择）

    Returns:
        LRPProblem 实例
    """
    data = parse_barreto_file(filepath)

    # 自动确定缩放因子
    if coordinate_scale is None:
        fname = os.path.basename(filepath).replace('.dat', '')
        if fname in BARRETO_INSTANCE_CONFIG:
            coordinate_scale = BARRETO_INSTANCE_CONFIG[fname]['scale']
        else:
            # 根据坐标范围自动推断
            all_x = [c[0] for c in data['depot_coords']] + [c[0] for c in data['customer_coords']]
            x_range = max(all_x) - min(all_x)
            if x_range > 500:
                coordinate_scale = 1
            else:
                coordinate_scale = 100

    # 缩放坐标
    customers = [(x * coordinate_scale, y * coordinate_scale)
                 for x, y in data['customer_coords']]
    depots = [(x * coordinate_scale, y * coordinate_scale)
              for x, y in data['depot_coords']]

    # 随机生成巡检时间 U(5, 15) min
    rng = np.random.RandomState(seed)
    n = len(customers)
    inspect_times = rng.uniform(inspect_time_min, inspect_time_max, size=n).tolist()

    # 构建 TaskPoint
    task_points = []
    for i, ((x, y), t) in enumerate(zip(customers, inspect_times)):
        task_points.append(TaskPoint(id=i, x=x, y=y, inspect_time=t))

    # 构建 CandidateAirport
    candidate_airports = []
    for i, (x, y) in enumerate(depots):
        candidate_airports.append(CandidateAirport(id=i, x=x, y=y))

    problem = LRPProblem(
        task_points=task_points,
        candidate_airports=candidate_airports,
        time_window=time_window,
        max_flight_time=max_flight_time
    )

    return problem


def list_barreto_instances() -> List[Tuple[str, int, int]]:
    """
    列出可用的 Barreto 实例

    Returns:
        [(filepath, n_customers, n_depots), ...] 列表
    """
    if not os.path.exists(BARRETO_DIR):
        print(f"[WARN] Barreto dir not found: {BARRETO_DIR}")
        return []

    instances = []
    for fn in sorted(os.listdir(BARRETO_DIR)):
        if not fn.startswith('coord') or not fn.endswith('.dat'):
            continue

        filepath = os.path.join(BARRETO_DIR, fn)
        data = parse_barreto_file(filepath)
        fname = fn.replace('.dat', '')

        # 只列出已配置的实例
        if fname in BARRETO_INSTANCE_CONFIG:
            instances.append((filepath, data['n_customers'], data['n_depots'], fname))

    return instances


if __name__ == '__main__':
    print("=" * 60)
    print("Barreto Loader - Test")
    print("=" * 60)

    instances = list_barreto_instances()
    print(f"\nFound {len(instances)} configured instances:")
    for fp, nc, nd, fname in instances:
        cfg = BARRETO_INSTANCE_CONFIG[fname]
        print(f"  {fname}: {nc} customers, {nd} depots, K={cfg['k']}, scale={cfg['scale']}")

    # 测试加载每个实例
    if instances:
        for fp, nc, nd, fname in instances:
            print(f"\n--- Testing load {fname} ---")
            problem = load_barreto_instance(fp, seed=42)
            cfg = BARRETO_INSTANCE_CONFIG[fname]
            print(f"  TaskPoints: {problem.n_tasks}")
            print(f"  Airports:   {problem.n_airports}")
            print(f"  K:          {cfg['k']}")
            xs = [tp.x for tp in problem.task_points]
            ys = [tp.y for tp in problem.task_points]
            print(f"  X range:    [{min(xs):.0f}, {max(xs):.0f}]")
            print(f"  Y range:    [{min(ys):.0f}, {max(ys):.0f}]")
            times = [tp.inspect_time for tp in problem.task_points]
            print(f"  Inspect:    [{min(times):.1f}, {max(times):.1f}] min")
            print("  OK!")

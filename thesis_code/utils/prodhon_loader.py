"""
Prodhon LRP 数据集加载器
将 Prodhon CLRP benchmark 实例转换为 LRPProblem 对象

数据格式（coordN-M-K.dat）:
  - N: 客户数, M: 设施数
  - 客户坐标 → 巡检点坐标
  - 设施坐标 → 候选机场坐标
  - 忽略：vehicle_capacity, depot_capacity, demands（与无人机巡检LRP不相关）
  - 巡检时间：根据与最近设施的距离比例生成（模拟实际巡检场景）
"""
import numpy as np
import os
from typing import List, Dict, Tuple, Optional

from utils.problem import TaskPoint, CandidateAirport, LRPProblem


def _resolve_prodhon_dir() -> str:
    """解析 Prodhon 数据目录。

    优先使用代码文件相对路径；若运行环境使用沙箱镜像目录，则回退到
    当前工作目录的父目录，确保项目目录中的真实数据可被定位。
    """
    project_root = os.environ.get('THESIS_PROJECT_ROOT')
    candidates = [
        os.path.join(
            project_root, '真实光伏数据分析', 'Instances_Prodhon_LRP', 'Instances_Prodhon_LRP'
        ) if project_root else None,
        os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            '真实光伏数据分析', 'Instances_Prodhon_LRP', 'Instances_Prodhon_LRP'
        ),
        os.path.abspath(os.path.join(
            os.getcwd(), '..', '真实光伏数据分析', 'Instances_Prodhon_LRP', 'Instances_Prodhon_LRP'
        )),
        os.path.abspath(os.path.join(
            os.getcwd(), '真实光伏数据分析', 'Instances_Prodhon_LRP', 'Instances_Prodhon_LRP'
        )),
    ]

    for path in candidates:
        if not path:
            continue
        if os.path.exists(path):
            return path

    return next(path for path in candidates if path)


# Prodhon 实例目录
PRODHON_DIR = _resolve_prodhon_dir()


def parse_prodhon_file(filepath: str) -> dict:
    """
    解析 Prodhon 数据集文件

    Returns:
        dict with keys: n_customers, n_depots, customers, depots,
                        vehicle_cap, depot_caps, demands
    """
    with open(filepath, 'r') as f:
        content = f.read()

    tokens = content.replace('\t', ' ').replace('\n', ' ').replace('\r', ' ').split()
    tokens = [t for t in tokens if t]
    tokens = list(map(int, tokens))

    n_customers = tokens[0]
    n_depots = tokens[1]
    idx = 2

    # 客户坐标 (x, y)
    customers = []
    for i in range(n_customers):
        x, y = tokens[idx], tokens[idx + 1]
        customers.append((x, y))
        idx += 2

    # 设施坐标 (x, y)
    depots = []
    for i in range(n_depots):
        x, y = tokens[idx], tokens[idx + 1]
        depots.append((x, y))
        idx += 2

    # 车辆容量（CLRP用，我们不用）
    vehicle_cap = tokens[idx]
    idx += 1

    # 设施容量（CLRP用，我们不用）
    depot_caps = []
    for i in range(n_depots):
        depot_caps.append(tokens[idx])
        idx += 1

    # 客户需求（CLRP用，我们不用）
    demands = []
    for i in range(n_customers):
        demands.append(tokens[idx])
        idx += 1

    return {
        'n_customers': n_customers,
        'n_depots': n_depots,
        'customers': customers,
        'depots': depots,
        'vehicle_cap': vehicle_cap,
        'depot_caps': depot_caps,
        'demands': demands,
    }


def _generate_inspect_times(
    customers: List[Tuple[float, float]],
    depots: List[Tuple[float, float]],
    demands: List[int] = None,
    strategy: str = 'demand'
) -> List[float]:
    """
    为每个巡检点生成巡检时间

    策略：
    - demand: 直接使用Prodhon数据集的客户需求量作为巡检时间（推荐）
      Prodhon数据集的demand范围约11~20，直接作为分钟数很合理
    - distance_based: 根据到最近设施的距离比例分配（已弃用）
    - uniform: 统一5分钟
    - random: 随机1-8分钟

    Args:
        customers: 客户坐标列表
        depots: 设施坐标列表
        demands: 客户需求量列表（Prodhon数据集原始字段）
        strategy: 生成策略

    Returns:
        每个点的巡检时间列表（分钟）
    """
    n = len(customers)

    if strategy == 'demand':
        if demands is None:
            raise ValueError("demand策略需要提供demands参数")
        # 直接使用客户需求量作为巡检时间（分钟）
        # Prodhon demand范围约11~20，对应巡检11~20分钟，合理
        return [float(d) for d in demands]

    depot_array = np.array(depots)

    if strategy == 'distance_based':
        # 计算每个客户到最近设施的距离
        min_distances = []
        for cx, cy in customers:
            dists = np.sqrt((depot_array[:, 0] - cx) ** 2 +
                            (depot_array[:, 1] - cy) ** 2)
            min_distances.append(dists.min())

        min_d = min(min_distances)
        max_d = max(min_distances)
        d_range = max_d - min_d if max_d > min_d else 1.0

        # 距离归一化到 [1, 8] 分钟
        inspect_times = []
        for d in min_distances:
            norm = (d - min_d) / d_range
            t = 1.0 + norm * 7.0
            inspect_times.append(round(t, 2))

        return inspect_times

    elif strategy == 'uniform':
        return [5.0] * n

    elif strategy == 'random':
        np.random.seed(42)
        return [round(np.random.uniform(1.0, 8.0), 2) for _ in range(n)]

    else:
        raise ValueError(f"未知巡检时间策略: {strategy}")


def load_prodhon_instance(
    filepath: str,
    inspect_time_strategy: str = 'demand',
    max_flight_time: float = 60.0,
    time_window: float = 540.0,
    coordinate_scale: float = 100.0
) -> LRPProblem:
    """
    加载 Prodhon 数据集实例并转换为 LRPProblem

    Args:
        filepath: Prodhon .dat 文件路径
        inspect_time_strategy: 巡检时间生成策略（默认'demand'，直接使用客户需求量）
        time_window: 时间窗口（分钟）
        coordinate_scale: 坐标缩放因子
        time_window: 时间窗口（分钟）
        coordinate_scale: 坐标缩放因子
            Prodhon 坐标范围约 [0,50]，乘以 scale 后变为 [0, 5000] 米
            这让距离更贴合实际（约 5km x 5km 区域）

    Returns:
        LRPProblem 实例
    """
    data = parse_prodhon_file(filepath)

    # 缩放坐标到米级别
    customers = [(x * coordinate_scale, y * coordinate_scale)
                 for x, y in data['customers']]
    depots = [(x * coordinate_scale, y * coordinate_scale)
              for x, y in data['depots']]

    # 生成巡检时间
    inspect_times = _generate_inspect_times(
        data['customers'], data['depots'],
        demands=data['demands'],
        strategy=inspect_time_strategy
    )

    # 构建 TaskPoint
    task_points = []
    for i, ((x, y), t) in enumerate(zip(customers, inspect_times)):
        task_points.append(TaskPoint(id=i, x=x, y=y, inspect_time=t))

    # 构建 CandidateAirport
    candidate_airports = []
    for i, (x, y) in enumerate(depots):
        candidate_airports.append(CandidateAirport(
            id=i, x=x, y=y
        ))

    problem = LRPProblem(
        task_points=task_points,
        candidate_airports=candidate_airports,
        time_window=time_window,
        max_flight_time=max_flight_time
    )

    return problem


def list_prodhon_instances(
    base_dir: str = None,
    sizes: List[int] = None
) -> List[Tuple[str, int, int]]:
    """
    列出可用的 Prodhon 实例

    Args:
        base_dir: 实例目录（默认自动查找）
        sizes: 过滤客户数量（如 [20, 50, 100]）

    Returns:
        [(filepath, n_customers, n_depots), ...] 列表
    """
    if base_dir is None:
        base_dir = PRODHON_DIR

    if not os.path.exists(base_dir):
        print(f"[WARN] Prodhon dir not found: {base_dir}")
        return []

    instances = []
    for fn in sorted(os.listdir(base_dir)):
        if not fn.startswith('coord') or not fn.endswith('.dat'):
            continue

        filepath = os.path.join(base_dir, fn)
        data = parse_prodhon_file(filepath)

        if sizes and data['n_customers'] not in sizes:
            continue

        instances.append((filepath, data['n_customers'], data['n_depots']))

    return instances


def get_prodhon_benchmark_set(
    base_dir: str = None,
    sizes: List[int] = None
) -> Dict[int, List[str]]:
    """
    获取按规模分组的 Prodhon 实例集

    Returns:
        {n_customers: [filepath, ...], ...}
    """
    instances = list_prodhon_instances(base_dir, sizes)
    groups = {}
    for filepath, n_cust, n_dep in instances:
        groups.setdefault(n_cust, []).append(filepath)
    return groups


if __name__ == '__main__':
    print("=" * 60)
    print("Prodhon Loader - Test")
    print("=" * 60)

    # 列出可用实例
    instances = list_prodhon_instances(sizes=[20, 50, 100, 200])
    print(f"\nFound {len(instances)} instances:")
    for fp, nc, nd in instances:
        print(f"  {os.path.basename(fp)}: {nc} customers, {nd} facilities")

    # 测试加载一个
    if instances:
        print(f"\n--- Testing load {os.path.basename(instances[0][0])} ---")
        problem = load_prodhon_instance(instances[0][0])
        print(f"  OK: {problem.n_tasks} tasks, {problem.n_airports} airports")

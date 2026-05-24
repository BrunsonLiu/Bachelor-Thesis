"""
真实数据加载器 - 从常州CSV构建LRPProblem对象
将CPVPD-2024数据库中常州市分布式光伏电站的真实地理数据转换为算法输入
"""
import numpy as np
import pandas as pd
import os
from typing import List, Tuple
from sklearn.cluster import KMeans

from utils.problem import TaskPoint, CandidateAirport, LRPProblem


def load_changzhou_csv(csv_path: str) -> pd.DataFrame:
    """读取常州光伏电站CSV文件"""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"找不到数据文件: {csv_path}")
    df = pd.read_csv(csv_path, encoding='utf-8-sig')
    print(f"成功读取 {len(df)} 个电站数据")
    print(f"  总面积: {df['Area'].sum() / 1e6:.2f} km²")
    print(f"  地理范围: 纬度 {df['latitude'].min():.3f}°~{df['latitude'].max():.3f}°, "
          f"经度 {df['longitude'].min():.3f}°~{df['longitude'].max():.3f}°")
    return df


def coord_to_meters(lats: np.ndarray, lons: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    将经纬度转换为平面坐标（米），以数据中心为原点
    使用简化的等距柱面投影，常州纬度约31.7°N，1°纬度≈111km，1°经度≈94.5km
    """
    ref_lat = lats.mean()
    ref_lon = lons.mean()

    # 转换为米（相对于中心点）
    x = (lons - ref_lon) * 111320 * np.cos(np.radians(ref_lat))
    y = (lats - ref_lat) * 110540  # 1°纬度 ≈ 110.54km

    return x, y


def compute_inspect_time(area: float) -> float:
    """
    根据电站面积计算巡检时间（分钟）

    公式: t = 5 + Area / 500
    - 5分钟：无人机起飞、悬停定位、降落的固定基础时间
    - Area/500：每500 m²增加1分钟巡检时间

    参数:
        area: 电站面积（m²）

    返回:
        巡检时间（分钟）
    """
    return 5.0 + area / 500.0


def generate_candidate_airports(
    task_points: List[TaskPoint],
    n_airports: int = None,
    method: str = 'kmeans',
    k_values: List[int] = None,
    perturbation: float = 100.0,
    seed: int = 42,
) -> List[CandidateAirport]:
    """
    基于巡检点分布生成候选机场位置

    Args:
        task_points: 巡检点列表
        n_airports: 候选机场数量（当k_values=None时使用）
        method: 生成方法，'kmeans' 或 'center'
        k_values: 多尺度K值列表，如[5,10]表示分别聚类5和10个中心后合并
        perturbation: 机场位置随机扰动范围（米），模拟真实选址偏差，设为0则不扰动
        seed: 随机种子（确保可复现）

    Returns:
        候选机场列表
    """
    coords = np.array([(tp.x, tp.y) for tp in task_points])
    weights = np.array([tp.inspect_time for tp in task_points])

    if k_values is not None and method == 'kmeans':
        # 多尺度聚类：分别用不同的K值聚类，合并中心
        # 例如 k_values=[5,10] → 5个区域级中心 + 10个社区级中心 = 15个候选机场
        all_centers = []
        for k in k_values:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            kmeans.fit(coords, sample_weight=weights)
            all_centers.append(kmeans.cluster_centers_)
        centers = np.vstack(all_centers)
    elif method == 'kmeans':
        # 单尺度聚类
        kmeans = KMeans(n_clusters=n_airports, random_state=42, n_init=10)
        kmeans.fit(coords, sample_weight=weights)
        centers = kmeans.cluster_centers_
    elif method == 'center':
        # 简单方式：均匀分布在区域的网格点上
        x_min, x_max = coords[:, 0].min(), coords[:, 0].max()
        y_min, y_max = coords[:, 1].min(), coords[:, 1].max()

        # 生成网格
        nx = int(np.ceil(np.sqrt(n_airports * (x_max - x_min) / max(y_max - y_min, 1))))
        ny = int(np.ceil(n_airports / nx))
        centers = []
        for i in range(nx):
            for j in range(ny):
                if len(centers) >= n_airports:
                    break
                cx = x_min + (i + 0.5) * (x_max - x_min) / nx
                cy = y_min + (j + 0.5) * (y_max - y_min) / ny
                centers.append([cx, cy])
        centers = np.array(centers[:n_airports])
    else:
        raise ValueError(f"未知方法: {method}")

    # 对聚类中心施加随机扰动，模拟真实选址偏差
    if perturbation > 0:
        rng = np.random.RandomState(seed)
        noise = rng.uniform(-perturbation, perturbation, size=centers.shape)
        centers = centers + noise

    airports = []
    for i, (cx, cy) in enumerate(centers):
        airports.append(CandidateAirport(
            id=i,
            x=float(cx),
            y=float(cy),

        ))

    return airports


def build_lrp_from_csv(
    csv_path: str,
    n_airports: int = 3,
    max_flight_time: float = 60.0,
    time_window: float = 540.0,
    airport_method: str = 'kmeans',
    k_values: List[int] = None,
    perturbation: float = 100.0,
) -> LRPProblem:
    """
    从常州CSV文件构建LRP问题实例

    Args:
        csv_path: 常州测试算例CSV文件路径
        n_airports: 候选机场数量（当k_values=None时使用）
        max_flight_time: 无人机最大续航时间（分钟）
        time_window: 时间窗口（分钟）
        airport_method: 候选机场生成方法
        k_values: 多尺度K值列表，如[5,10]表示分别聚类5和10个中心后合并
        perturbation: 机场位置随机扰动范围（米），模拟真实选址偏差

    Returns:
        LRPProblem实例
    """
    # 读取CSV
    df = load_changzhou_csv(csv_path)

    # 经纬度转平面坐标（米）
    x_coords, y_coords = coord_to_meters(
        df['latitude'].values,
        df['longitude'].values
    )

    # 打印坐标范围（便于理解问题规模）
    x_range = x_coords.max() - x_coords.min()
    y_range = y_coords.max() - y_coords.min()
    print(f"  平面坐标范围: {x_range/1000:.1f}km × {y_range/1000:.1f}km")

    # 构建巡检点
    task_points = []
    for i in range(len(df)):
        inspect_time = compute_inspect_time(df['Area'].iloc[i])
        task_points.append(TaskPoint(
            id=i,
            x=float(x_coords[i]),
            y=float(y_coords[i]),
            inspect_time=inspect_time
        ))

    print(f"  巡检点数: {len(task_points)}")
    print(f"  平均巡检时间: {np.mean([tp.inspect_time for tp in task_points]):.1f} min")
    print(f"  最大巡检时间: {np.max([tp.inspect_time for tp in task_points]):.1f} min")

    # 生成候选机场
    airports = generate_candidate_airports(
        task_points, n_airports, method=airport_method, k_values=k_values,
        perturbation=perturbation,
    )
    print(f"  候选机场数: {len(airports)}（方法: {airport_method}, K值: {k_values}, 扰动: ±{perturbation}m）")

    # 计算平均巡检点到最近机场的距离
    ap_coords = np.array([(a.x, a.y) for a in airports])
    tp_coords = np.array([(tp.x, tp.y) for tp in task_points])
    min_dists = []
    for tc in tp_coords:
        dists = np.sqrt(np.sum((ap_coords - tc) ** 2, axis=1))
        min_dists.append(dists.min())
    avg_dist = np.mean(min_dists)
    print(f"  平均到最近机场距离: {avg_dist/1000:.1f} km")
    from config import UAVConfig
    print(f"  飞行速度: {UAVConfig.flight_speed} m/s "
          f"≈ {UAVConfig.flight_speed * 60:.0f} m/min "
          f"≈ {UAVConfig.flight_speed * 3.6:.0f} km/h")
    print(f"  续航约束: {max_flight_time} min "
          f"≈ {max_flight_time * UAVConfig.flight_speed * 60 / 1000:.1f} km 单程")

    # 构建LRP问题
    problem = LRPProblem(
        task_points=task_points,
        candidate_airports=airports,
        time_window=time_window,
        max_flight_time=max_flight_time
    )

    print(f"\n LRP问题实例构建完成:")
    print(f"  n_tasks={problem.n_tasks}, n_airports={problem.n_airports}")
    print(f"  max_flight_time={max_flight_time}min")

    return problem


# 常州数据集配置：直接用n值驱动
CHANGZHOU_CONFIG = {
    20:  {'csv': 'test_case_小规模_n20.csv',   'k_values': [1, 3]},
    40:  {'csv': 'test_case_中规模_n40.csv',   'k_values': [2, 4]},
    80:  {'csv': 'test_case_大规模_n80.csv',   'k_values': [3, 7]},
    100: {'csv': 'test_case_超大规模_100_n100.csv', 'k_values': [3, 7]},
}


def build_lrp_from_n(n: int, base_dir: str = None, **kwargs) -> LRPProblem:
    """根据任务数n直接构建常州LRP问题实例

    Args:
        n: 巡检任务数量 (20, 40, 80, 100)
        base_dir: 光伏数据分析目录路径
        **kwargs: 传递给build_lrp_from_csv的其他参数

    Returns:
        LRPProblem实例
    """
    if n not in CHANGZHOU_CONFIG:
        raise ValueError(f"未知规模: n={n}，可选: {list(CHANGZHOU_CONFIG.keys())}")

    if base_dir is None:
        base_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            '真实光伏数据分析',
            '数据文件'
        )

    cfg = CHANGZHOU_CONFIG[n]
    csv_path = os.path.join(base_dir, cfg['csv'])
    k_values = cfg['k_values']
    n_airports = sum(k_values)

    return build_lrp_from_csv(
        csv_path=csv_path,
        n_airports=n_airports,
        k_values=k_values,
        **kwargs
    )


def get_default_csv_path(scale: str, base_dir: str = None) -> str:
    """
    获取默认的常州测试算例CSV路径
    
    Args:
        scale: 规模 ('small', 'medium', 'large')
        base_dir: 光伏数据分析目录路径
    
    Returns:
        CSV文件绝对路径
    """
    if base_dir is None:
        # 默认路径：thesis_code 的上级目录（项目根目录）下的 真实光伏数据分析/数据文件
        base_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            '真实光伏数据分析',
            '数据文件'
        )

    scale_map = {
        'small': 'test_case_小规模_n20.csv',
        'medium': 'test_case_中规模_n40.csv',
        'large': 'test_case_大规模_n80.csv',
        'xlarge': 'test_case_超大规模_100_n100.csv',
    }

    if scale not in scale_map:
        raise ValueError(f"未知规模: {scale}，可选: {list(scale_map.keys())}")

    return os.path.join(base_dir, scale_map[scale])


# 建议的机场数量（根据问题规模调整）
# 常州数据空间跨度大（76km），需要更多候选机场覆盖
RECOMMENDED_AIRPORTS = {
    20: 6,   # 小规模：6个候选机场
    40: 10,  # 中规模：10个候选机场
    80: 15,  # 大规模：15个候选机场
}


if __name__ == '__main__':
    print("=" * 60)
    print("常州真实数据加载器 - 测试")
    print("=" * 60)

    for scale in ['small', 'medium', 'large']:
        print(f"\n--- {scale} 规模 ---")
        csv_path = get_default_csv_path(scale)
        if os.path.exists(csv_path):
            n = int(os.path.basename(csv_path).split('_n')[1].split('.')[0])
            n_ap = RECOMMENDED_AIRPORTS.get(n, 5)
            problem = build_lrp_from_csv(csv_path, n_airports=n_ap)
        else:
            print(f"  文件不存在: {csv_path}")

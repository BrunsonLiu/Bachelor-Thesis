"""
光伏电站无人机巡检选址-路径问题（LRP）
考虑多候选机场、多无人机协同、多次起飞的巡检优化
"""
import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional, Set, NamedTuple
import math

try:
    from typing_extensions import Self
except ImportError:
    from typing import Self


# ============================================================
# 统一类型导出 — 所有算法文件应从此模块导入
# ============================================================

class Objectives(NamedTuple):
    """双目标函数值 (总飞行距离[m], 巡检总完成时间C_max[min])
    
    f1 = total_distance: 所有无人机所有trip的飞行距离之和 (单位: 米)
    f2 = C_max: 所有机场的最大完成时间 (单位: 分钟)
    K值(机场数量)作为外生参数，不是优化目标
    """
    total_distance: float
    cmax: float

    @property
    def f1(self) -> float:
        return self.total_distance

    @property
    def f2(self) -> float:
        return self.cmax


Trip = List[int]  # 单次起飞的巡检任务点序列, e.g. [3, 7, 12]
Tour = List[Trip]  # 某机场的所有起飞序列, e.g. [[3, 7], [12, 5, 1]]


@dataclass
class TaskPoint:
    """巡检任务点（代表一个光伏区域）"""
    id: int
    x: float
    y: float
    inspect_time: float


@dataclass
class CandidateAirport:
    """候选机场"""
    id: int
    x: float
    y: float



@dataclass
class UAV:
    """无人机参数"""
    id: int
    max_flight_time: float = 60.0
    flight_speed: float = 15.0
    cruise_power: float = 250.0
    hover_power: float = 200.0
    charge_time: float = 5.0


@dataclass
class LRPSolution:
    """LRP问题的解"""
    problem: 'LRPProblem'

    # 机场选址决策 z_k: 哪些机场被开启
    open_airports: Set[int] = field(default_factory=set)

    # 任务分配决策 v_jk: 每个任务点分配给哪个机场
    task_allocation: Dict[int, int] = field(default_factory=dict)

    # 路径决策: 每个机场的无人机每次起飞的飞行路径
    # routes[airport_id] = [[task1, task2], [task3, task4], ...] 表示多次起飞
    routes: Dict[int, List[List[int]]] = field(default_factory=dict)

    # 双目标函数值: Objectives(total_distance, C_max)
    # f1=总飞行距离(所有无人机所有trip的飞行距离之和)
    # f2=C_max(所有机场的最大完成时间)
    # K值(机场数量)作为外生参数，不是优化目标
    objectives: Objectives = Objectives(float('inf'), float('inf'))

    def copy(self) -> Self:
        new_sol = LRPSolution(self.problem)
        new_sol.open_airports = self.open_airports.copy()
        new_sol.task_allocation = self.task_allocation.copy()
        new_sol.routes = {k: [r.copy() for r in v] for k, v in self.routes.items()}
        new_sol.objectives = self.objectives
        return new_sol

    def sync_task_allocation(self):
        """根据routes同步更新task_allocation"""
        self.task_allocation = {}
        for airport_id, trips in self.routes.items():
            for route in trips:
                for task_id in route:
                    self.task_allocation[task_id] = airport_id

    def compute_objectives(self):
        """
        计算双目标函数值
        f1: 总飞行距离 = sum(所有无人机所有trip的飞行距离)
        f2: 巡检总完成时间 C_max = max_{k}(机场k的完成时间)
        K值(机场数量)由外生参数固定，不是优化目标
        """
        # 先同步task_allocation
        self.sync_task_allocation()
        
        # 安全检查：确保所有有routes的机场都在open_airports中
        for airport_id in list(self.routes.keys()):
            if airport_id not in self.open_airports and self.routes[airport_id]:
                self.open_airports.add(airport_id)
        
        # 安全检查：确保open_airports中的机场在routes中也有记录
        for airport_id in self.open_airports:
            if airport_id not in self.routes:
                self.routes[airport_id] = []

        # 目标1: 总飞行距离
        total_distance = 0.0
        # 目标2: 巡检总完成时间 C_max
        C_max = 0.0

        for airport_id in self.open_airports:
            if airport_id in self.routes:
                trips = self.routes[airport_id]
                # 计算该机场的总飞行距离
                for trip in trips:
                    if not trip:
                        continue
                    # 机场 → 第一个任务点
                    a_idx = self.problem.get_airport_index_in_matrix(airport_id)
                    t_idx = self.problem.get_task_index_in_matrix(trip[0])
                    total_distance += self.problem.distance_matrix[a_idx][t_idx]
                    # 任务点之间
                    for i in range(len(trip) - 1):
                        t1_idx = self.problem.get_task_index_in_matrix(trip[i])
                        t2_idx = self.problem.get_task_index_in_matrix(trip[i + 1])
                        total_distance += self.problem.distance_matrix[t1_idx][t2_idx]
                    # 最后一个任务点 → 机场
                    t_last_idx = self.problem.get_task_index_in_matrix(trip[-1])
                    total_distance += self.problem.distance_matrix[t_last_idx][a_idx]
                # 计算该机场的完成时间
                completion_time = self.problem.compute_tour_completion_time(airport_id, trips)
                C_max = max(C_max, completion_time)

        self.objectives = Objectives(total_distance, C_max)

    def dominates(self, other: Self) -> bool:
        """Pareto支配判断"""
        if self is other:
            return False

        better = False
        for i in range(2):
            if self.objectives[i] > other.objectives[i]:
                return False
            if self.objectives[i] < other.objectives[i]:
                better = True

        return better


class LRPProblem:
    """光伏电站无人机巡检选址-路径问题 (Location-Routing Problem)"""

    def __init__(
        self,
        task_points: List[TaskPoint],
        candidate_airports: List[CandidateAirport],
        time_window: float = 540.0,  # 9小时 = 540分钟
        max_flight_time: float = 60.0,  # 无人机最大续航时间（分钟）
    ):
        self.task_points = task_points
        self.candidate_airports = candidate_airports
        self.time_window = time_window

        self.n_tasks = len(task_points)
        self.n_airports = len(candidate_airports)

        # 为每个候选机场创建一架无人机
        self.uavs: Dict[int, UAV] = {
            i: UAV(id=i, max_flight_time=max_flight_time)
            for i in range(self.n_airports)
        }

        self.distance_matrix = self._compute_distance_matrix()

    def _compute_distance_matrix(self) -> np.ndarray:
        """计算距离矩阵"""
        n = self.n_tasks + self.n_airports
        matrix = np.zeros((n, n))

        nodes = self.candidate_airports + self.task_points

        for i in range(n):
            for j in range(n):
                if i != j:
                    dx = nodes[i].x - nodes[j].x
                    dy = nodes[i].y - nodes[j].y
                    matrix[i][j] = np.sqrt(dx**2 + dy**2)

        return matrix

    def get_task_coords(self, task_id: int) -> Tuple[float, float]:
        return self.task_points[task_id].x, self.task_points[task_id].y

    def get_airport_coords(self, airport_id: int) -> Tuple[float, float]:
        return self.candidate_airports[airport_id].x, self.candidate_airports[airport_id].y

    def get_task_index_in_matrix(self, task_id: int) -> int:
        return self.n_airports + task_id

    def get_airport_index_in_matrix(self, airport_id: int) -> int:
        return airport_id

    def compute_flight_time(self, from_idx: int, to_idx: int) -> float:
        """计算飞行时间（分钟）"""
        distance = self.distance_matrix[from_idx][to_idx]
        return distance / self.uavs[0].flight_speed / 60.0

    def compute_trip_time(self, airport_id: int, route: List[int]) -> float:
        """
        计算单次起飞的总时间（飞行时间 + 巡检时间）
        对应论文约束 (3-7) 的左边部分
        """
        if not route:
            return 0.0

        total_time = 0.0
        current_idx = self.get_airport_index_in_matrix(airport_id)

        for task_id in route:
            task_idx = self.get_task_index_in_matrix(task_id)
            # 飞行时间
            flight_time = self.compute_flight_time(current_idx, task_idx)
            total_time += flight_time
            # 巡检时间
            total_time += self.task_points[task_id].inspect_time
            current_idx = task_idx

        # 返回机场的飞行时间
        return_to_time = self.compute_flight_time(
            current_idx, self.get_airport_index_in_matrix(airport_id)
        )
        total_time += return_to_time

        return total_time

    def is_trip_feasible(self, airport_id: int, route: List[int]) -> bool:
        """检查单次起飞是否满足续航约束 (3-7)"""
        uav = self.uavs[airport_id]
        total_time = self.compute_trip_time(airport_id, route)
        return total_time <= uav.max_flight_time

    def compute_tour_completion_time(
        self,
        airport_id: int,
        trips: List[List[int]]
    ) -> float:
        """
        计算某机场无人机完成所有任务的时刻 t_kr
        对应论文约束 (3-8) 和 (3-9)
        """
        if not trips:
            return 0.0

        uav = self.uavs[airport_id]
        current_time = 0.0

        for i, route in enumerate(trips):
            if not route:
                continue

            trip_time = self.compute_trip_time(airport_id, route)

            if i == 0:
                # 第一次起飞: t_k1 = 本次飞行总时间 (约束 3-8)
                current_time = trip_time
            else:
                # 后续起飞: t_k,r+1 = t_kr + T_charge + 本次飞行时间 (约束 3-9)
                current_time = current_time + uav.charge_time + trip_time

        return current_time

    def compute_total_completion_time(self, solution: LRPSolution) -> float:
        """计算整体巡检完成时间 C_max"""
        C_max = 0.0
        for airport_id in solution.open_airports:
            if airport_id in solution.routes:
                completion_time = self.compute_tour_completion_time(
                    airport_id, solution.routes[airport_id]
                )
                C_max = max(C_max, completion_time)
        return C_max

    def is_solution_feasible(self, solution: LRPSolution) -> bool:
        """检查解是否满足所有约束"""
        # 检查任务全覆盖约束 (3-1)
        allocated_tasks = set()
        for airport_id, trips in solution.routes.items():
            for route in trips:
                for task_id in route:
                    allocated_tasks.add(task_id)

        if len(allocated_tasks) != self.n_tasks:
            return False

        # 检查机场启用约束 (3-3): 只有开启的机场才能分配任务
        for airport_id in solution.routes:
            if airport_id not in solution.open_airports:
                return False

        # 检查任务分配一致性
        for airport_id, trips in solution.routes.items():
            for route in trips:
                for task_id in route:
                    if task_id not in solution.task_allocation:
                        return False
                    if solution.task_allocation[task_id] != airport_id:
                        return False

        # 检查续航约束 (3-7)
        for airport_id, trips in solution.routes.items():
            for route in trips:
                if not self.is_trip_feasible(airport_id, route):
                    return False

        # 检查时间窗口约束 (3-11 的隐含约束)
        total_time = self.compute_total_completion_time(solution)
        if total_time > self.time_window:
            return False

        return True

    def create_empty_solution(self) -> LRPSolution:
        """创建空解"""
        return LRPSolution(problem=self)

    def repair_solution(self, solution: LRPSolution) -> LRPSolution:
        """修复解以满足所有约束（不改变机场数量K）

        修复顺序（严格遵守）：
        1. 任务全覆盖 (3-1): 补全遗漏任务（只在已开启机场中分配）
        2. 续航约束 (3-7): 拆分超续航的trip（单任务超续航则迁移到其他已开启机场）
        3. 时间窗口约束 (3-11): 瓶颈机场负载均衡迁移（将瓶颈机场的远距离任务迁移到其他机场）
        
        注意: K(机场数量)为外生参数，repair不改变open_airports

        Returns:
            修复后的解（尽可能满足所有约束）
        """
        sol = solution.copy()

        # 确保open_airports中的机场在routes中
        for aid in sol.open_airports:
            if aid not in sol.routes:
                sol.routes[aid] = []

        if not sol.open_airports:
            return sol

        # ============================================================
        # 步骤1: 任务全覆盖 — 确保所有task_id都在routes中
        # 只在已开启机场中分配（不开新机场）
        # ============================================================
        assigned_tasks = set()
        for aid, trips in sol.routes.items():
            for trip in trips:
                for tid in trip:
                    assigned_tasks.add(tid)

        missing_tasks = set(range(self.n_tasks)) - assigned_tasks

        if missing_tasks:
            for tid in missing_tasks:
                t_idx = self.get_task_index_in_matrix(tid)

                # 在已开启机场中找最近且满足续航的
                best_aid = None
                best_dist = float('inf')
                for aid in list(sol.open_airports):
                    a_idx = self.get_airport_index_in_matrix(aid)
                    d = self.distance_matrix[a_idx][t_idx]
                    if self.is_trip_feasible(aid, [tid]) and d < best_dist:
                        best_dist = d
                        best_aid = aid

                # 如果没有机场满足续航，选最近的
                if best_aid is None:
                    continue

                # 尝试插入到已有trip
                added = False
                for trip in sol.routes[best_aid]:
                    for pos in range(len(trip) + 1):
                        test_trip = trip[:pos] + [tid] + trip[pos:]
                        if self.is_trip_feasible(best_aid, test_trip):
                            trip.insert(pos, tid)
                            added = True
                            break
                    if added:
                        break

                if not added:
                    sol.routes[best_aid].append([tid])

        # ============================================================
        # 步骤2: 续航约束 (3-7) — 拆分超续航的trip
        # 单任务超续航 → 迁移到其他已开启机场（不开新机场）
        # ============================================================
        for _ in range(5):  # 最多5轮迭代
            all_feasible = True
            for aid in list(sol.routes.keys()):
                new_trips = []
                for trip in sol.routes[aid]:
                    if not trip:
                        continue
                    if self.is_trip_feasible(aid, trip):
                        new_trips.append(trip)
                    else:
                        all_feasible = False
                        if len(trip) == 1:
                            tid = trip[0]
                            # 迁移到其他已开启的可行机场
                            migrated = False
                            for alt_aid in sol.open_airports:
                                if alt_aid != aid and self.is_trip_feasible(alt_aid, [tid]):
                                    if alt_aid not in sol.routes:
                                        sol.routes[alt_aid] = []
                                    sol.routes[alt_aid].append([tid])
                                    migrated = True
                                    break
                            if not migrated:
                                # 无法迁移时不再保留明知不可行的trip，交由后续可行性检查判定
                                continue
                        else:
                            # 贪心拆分：尽可能保留大子序列，减少起飞次数
                            # 从当前位置贪心扩展子序列，直到不可行
                            current_sub = [trip[0]]
                            for tid in trip[1:]:
                                if self.is_trip_feasible(aid, current_sub + [tid]):
                                    current_sub.append(tid)
                                else:
                                    new_trips.append(current_sub)
                                    current_sub = [tid]
                            if current_sub:
                                new_trips.append(current_sub)
                sol.routes[aid] = new_trips

            # 检查是否所有trip都已可行
            sol.routes = {a: [t for t in trips if t] for a, trips in sol.routes.items()}
            sol.routes = {a: trips for a, trips in sol.routes.items() if trips}
            if all_feasible:
                break

        # ============================================================
        # 步骤3: 时间窗口约束 (3-11) — 瓶颈机场负载均衡迁移
        # 找到C_max最大的瓶颈机场，尝试将远距离任务迁移到其他机场
        # ============================================================
        no_migrate_count = 0  # 连续无有效迁移计数器（早退用）
        for _ in range(10):  # 最多10轮迁移
            cmax = self.compute_total_completion_time(sol)
            if cmax <= self.time_window:
                break  # 已满足时间窗口

            # 缓存各机场C_max，避免内层循环重复计算
            airport_cmax_cache = {}
            for aid in sol.open_airports:
                if aid in sol.routes and sol.routes[aid]:
                    airport_cmax_cache[aid] = self.compute_tour_completion_time(
                        aid, sol.routes[aid]
                    )

            # 找瓶颈机场
            bottleneck_aid = None
            bottleneck_cmax = 0
            for aid, ct in airport_cmax_cache.items():
                if ct > bottleneck_cmax:
                    bottleneck_cmax = ct
                    bottleneck_aid = aid

            if bottleneck_aid is None:
                break

            # 找瓶颈机场中距离最远的任务（迁移它收益最大）
            trips = sol.routes[bottleneck_aid]
            best_migrate = None  # (trip_idx, task_pos_in_trip, task_id, target_aid, reduction)
            best_reduction = 0

            for trip_idx, trip in enumerate(trips):
                if not trip:
                    continue
                for pos_in_trip, tid in enumerate(trip):
                    # 尝试迁移到其他机场
                    for target_aid in sol.open_airports:
                        if target_aid == bottleneck_aid:
                            continue
                        # 检查目标机场是否能接受（续航可行）
                        if not self.is_trip_feasible(target_aid, [tid]):
                            continue
                        # 快速估算：移除tid后瓶颈机场的C_max上限
                        # 移除一个任务的trip_time >= 单点trip_time，所以新C_max <= 旧C_max - 单点trip_time
                        # 如果单点trip_time本身就很大，那减去后也不满足时间窗，可以跳过
                        # 但这里用精确估算
                        # 移除tid后的trip
                        new_trip = trip[:pos_in_trip] + trip[pos_in_trip + 1:]
                        if new_trip:
                            new_trips_list = trips[:trip_idx] + [new_trip] + trips[trip_idx + 1:]
                        else:
                            new_trips_list = trips[:trip_idx] + trips[trip_idx + 1:]
                        if not new_trips_list:
                            continue
                        new_bottleneck_cmax = self.compute_tour_completion_time(
                            bottleneck_aid, new_trips_list
                        )
                        reduction = bottleneck_cmax - new_bottleneck_cmax
                        if reduction > best_reduction:
                            best_reduction = reduction
                            best_migrate = (trip_idx, tid, target_aid)

            if best_migrate is None or best_reduction <= 0:
                no_migrate_count += 1
                if no_migrate_count >= 2:  # 连续2轮无法迁移，提前退出
                    break
                continue

            # 有有效迁移，重置计数器
            no_migrate_count = 0

            # 执行迁移
            trip_idx, tid, target_aid = best_migrate
            # 从瓶颈机场移除
            trip = sol.routes[bottleneck_aid][trip_idx]
            trip.remove(tid)
            if not trip:
                sol.routes[bottleneck_aid].pop(trip_idx)
            # 添加到目标机场（作为新trip）
            if target_aid not in sol.routes:
                sol.routes[target_aid] = []
            sol.routes[target_aid].append([tid])

        # 清理
        sol.routes = {aid: [t for t in trips if t] for aid, trips in sol.routes.items()}
        sol.routes = {aid: trips for aid, trips in sol.routes.items() if trips}

        for aid in list(sol.routes.keys()):
            sol.open_airports.add(aid)
        for aid in list(sol.open_airports):
            if aid not in sol.routes:
                sol.routes[aid] = []

        sol.compute_objectives()
        return sol


# 为了兼容性，保留别名（可选）
PVInspectionProblem = LRPProblem

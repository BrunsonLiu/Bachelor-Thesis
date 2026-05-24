"""
MOEA/D-ACO-ALNS vs ACO-ALNS 对比实验
========================================

目的: 验证 MOEA/D 分解框架相比加权标量化的优势

测试实例:
  - n=20: coord20-5-1 (小规模)
  - n=50: coord50-5-2 (中规模)
  - n=100: coord100-10-1 (大规模)

对比算法:
  1. ACO-ALNS (加权标量化 + ALNS) - 原始算法
  2. MOEA/D-ACO-ALNS (Tchebycheff分解 + ACO + ALNS) - 新算法
  3. MOEA/D (标准分解 + 交叉变异) - 基准对照

输出:
  - results/comparison_moead_aco_alns/ 目录下保存JSON结果
  - 终端输出对比表格
  - 生成Pareto前沿对比图

用法:
  python run_moead_comparison.py [--instances all] [--seeds 42,123,456] [--time-limit 60]
"""
import scripts  # noqa: F401 — sets up sys.path for thesis_code imports
import os
import json
import time
import argparse
from datetime import datetime
from typing import List, Dict, Tuple, Optional
from collections import defaultdict

import numpy as np

from utils.logging_config import setup_logging, get_logger
logger = get_logger("moead_comparison")

from config import PRODHON_K_MAP
from utils.prodhon_loader import load_prodhon_instance, PRODHON_DIR
from utils.experiment_utils import (
    compute_hypervolume,
    serialize_solution,
)


# ======================================================================
# 算法工厂
# ======================================================================

def create_algorithm(algo_name: str, problem, k: int,
                     time_limit: float, seed: int):
    """创建算法实例"""
    if algo_name == "moaco_alns":
        from algorithm.mo_aco_alns import MOACOAlgorithmWithALNS
        return MOACOAlgorithmWithALNS(
            problem=problem,
            n_airports_open=k,
            time_limit=time_limit,
            random_seed=seed
        )
    elif algo_name == "moead_aco_alns":
        from algorithm.moead_aco_alns import MOEAD_ACO_ALNS
        return MOEAD_ACO_ALNS(
            problem=problem,
            n_airports_open=k,
            population_size=7,              # 7个子问题（与原算法λ方向数一致）
            neighborhood_size=5,             # 邻域大小5
            time_limit=time_limit,
            random_seed=seed
        )
    elif algo_name == "moead":
        from algorithm.moead import MOEAD
        return MOEAD(
            problem=problem,
            n_airports_open=k,
            population_size=100,
            neighborhood_size=20,
            mutation_rate=0.3,
            time_limit=time_limit
        )
    else:
        raise ValueError(f"Unknown algorithm: {algo_name}")


# ======================================================================
# 实例选择
# ======================================================================

def get_test_instances(mode: str = "representative") -> List[Tuple[str, int]]:
    """获取测试实例列表

    Args:
        mode: "representative" (代表性), "all" (全部18个), "small" (仅小规模)

    Returns:
        [(instance_name, K), ...]
    """
    instances = []

    if mode in ("representative", "all"):
        # 小规模 n=20, K=2
        instances.append(("coord20-5-1", PRODHON_K_MAP[20]))
        if mode == "all":
            instances.append(("coord20-5-2", PRODHON_K_MAP[20]))

    if mode in ("representative", "all"):
        # 中规模 n=50, K=3
        instances.append(("coord50-5-2", PRODHON_K_MAP[50]))
        if mode == "all":
            instances.extend([
                ("coord50-5-1", PRODHON_K_MAP[50]),
                ("coord50-5-3", PRODHON_K_MAP[50]),
            ])

    if mode in ("representative", "all"):
        # 大规模 n=100, K=6
        instances.append(("coord100-10-1", PRODHON_K_MAP[100]))
        if mode == "all":
            instances.extend([
                ("coord100-10-2", PRODHON_K_MAP[100]),
                ("coord100-10-3", PRODHON_K_MAP[100]),
            ])

    return instances


# ======================================================================
# 单次运行
# ======================================================================

def run_single_experiment(algo_name: str, problem, k: int,
                          time_limit: float, seed: int) -> Dict:
    """运行单次实验

    Returns:
        结果字典 {
            'algorithm': str,
            'seed': int,
            'time': float,
            'hv': float,
            'archive': List[LRPSolution],
            'best_f1': float,
            'best_f2': float,
            'archive_size': int
        }
    """
    logger.info(f"[{algo_name}] Seed {seed} 开始...")

    start_time = time.time()

    try:
        algo = create_algorithm(algo_name, problem, k, time_limit, seed)
        archive = algo.solve()

        elapsed = time.time() - start_time

        # 计算指标
        hv = compute_hypervolume(archive, (452000.0, 630.0))
        best_f1 = min(s.objectives[0] for s in archive) if archive else float('inf')
        best_f2 = min(s.objectives[1] for s in archive) if archive else float('inf')

        result = {
            'algorithm': algo_name,
            'seed': seed,
            'time': elapsed,
            'hv': hv,
            'best_f1': best_f1,
            'best_f2': best_f2,
            'archive_size': len(archive),
            'archive': [serialize_solution(s, problem) for s in archive[:50]],  # 只保存前50个解
            'gen_log': getattr(algo, 'gen_log', [])
        }

        logger.info(f"[{algo_name}] Seed {seed} 完成: HV={hv:.2e}, "
                   f"f1={best_f1/1000:.2f}km, f2={best_f2:.1f}min, "
                   f"时间={elapsed:.1f}s")

        return result

    except Exception as e:
        logger.error(f"[{algo_name}] Seed {seed} 失败: {str(e)}")
        import traceback
        traceback.print_exc()
        return {
            'algorithm': algo_name,
            'seed': seed,
            'time': 0,
            'hv': 0,
            'best_f1': float('inf'),
            'best_f2': float('inf'),
            'archive_size': 0,
            'archive': [],
            'error': str(e)
        }


# ======================================================================
# 主实验流程
# ======================================================================

def main():
    parser = argparse.ArgumentParser(description='MOEA/D-ACO-ALNS 对比实验')
    parser.add_argument('--mode', type=str, default='representative',
                       choices=['representative', 'all', 'small'],
                       help='实例选择模式 (default: representative)')
    parser.add_argument('--seeds', type=str, default='42,123,456',
                       help='随机种子列表 (逗号分隔)')
    parser.add_argument('--time-limit', type=float, default=60,
                       help='单次运行时间限制秒数 (default: 60)')
    parser.add_argument('--algorithms', type=str, default='moaco_alns,moead_aco_alns,moead',
                       help='对比算法列表 (逗号分隔)')
    parser.add_argument('--output-dir', type=str,
                       default=os.path.join('results', 'comparison_moead_aco_alns'),
                       help='输出目录')
    args = parser.parse_args()

    # 解析参数
    seeds = [int(s) for s in args.seeds.split(',')]
    algorithms = args.algorithms.split(',')
    instances = get_test_instances(args.mode)

    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)

    # 日志文件
    log_file = os.path.join(args.output_dir, f'comparison_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log')
    setup_logging(file=log_file)

    logger.info("=" * 80)
    logger.info("MOEA/D-ACO-ALNS vs ACO-ALNS 对比实验")
    logger.info("=" * 80)
    logger.info(f"实例模式: {args.mode} ({len(instances)} 个)")
    logger.info(f"算法: {algorithms}")
    logger.info(f"种子: {seeds}")
    logger.info(f"时间限制: {args.time_limit}s")
    logger.info(f"输出目录: {args.output_dir}")
    logger.info("=" * 80)

    # 存储所有结果
    all_results = defaultdict(list)

    total_runs = len(instances) * len(algorithms) * len(seeds)
    current_run = 0

    # 遍历每个实例
    for instance_name, k in instances:
        logger.info(f"\n{'='*60}")
        logger.info(f"实例: {instance_name}, K={k}")
        logger.info(f"{'='*60}")

        # 加载问题实例
        try:
            instance_path = os.path.join(PRODHON_DIR, f"{instance_name}.dat")
            problem = load_prodhon_instance(instance_path)
            logger.info(f"问题加载成功: {problem.n_tasks}任务, {problem.n_airports}候选机场")
        except Exception as e:
            logger.error(f"无法加载实例 {instance_name}: {e}")
            continue

        # 遍历每个算法
        for algo_name in algorithms:
            # 遍历每个种子
            for seed in seeds:
                current_run += 1
                logger.info(f"\n--- 进度: [{current_run}/{total_runs}] "
                           f"{instance_name} | {algo_name} | seed={seed} ---")

                result = run_single_experiment(
                    algo_name, problem, k, args.time_limit, seed
                )

                result['instance'] = instance_name
                result['K'] = k
                all_results[f"{instance_name}_{algo_name}"].append(result)

        # 保存当前实例的中间结果
        instance_result_file = os.path.join(
            args.output_dir, f'results_{instance_name}.json'
        )
        with open(instance_result_file, 'w') as f:
            json.dump(dict(all_results), f, indent=2, default=str)

    # ==================================================================
    # 汇总统计
    # ==================================================================

    logger.info(f"\n{'='*80}")
    logger.info("实验完成! 汇总统计:")
    logger.info(f"{'='*80}")

    # 打印汇总表格
    print("\n" + "=" * 120)
    print("MOEA/D-ACO-ALNS vs ACO-ALNS 对比结果")
    print("=" * 120)
    print(f"{'实例':<20} {'算法':<25} {'HV均值':>12} {'HV标准差':>12} "
          f"{'f1(km)':>10} {'Cmax(min)':>12} {'档案大小':>10}")
    print("-" * 120)

    summary_data = []

    for instance_name, k in instances:
        for algo_name in algorithms:
            key = f"{instance_name}_{algo_name}"
            results = all_results.get(key, [])

            if not results:
                continue

            # 过滤掉错误的结果
            valid_results = [r for r in results if 'error' not in r]

            if not valid_results:
                print(f"{instance_name:<20} {algo_name:<25} {'ERROR':>12}")
                continue

            # 计算统计数据
            hvs = [r['hv'] for r in valid_results]
            f1s = [r['best_f1'] / 1000 for r in valid_results]  # 转为km
            f2s = [r['best_f2'] for r in valid_results]
            archive_sizes = [r['archive_size'] for r in valid_results]

            hv_mean = np.mean(hvs)
            hv_std = np.std(hvs)
            f1_mean = np.mean(f1s)
            f2_mean = np.mean(f2s)
            archive_mean = np.mean(archive_sizes)

            print(f"{instance_name:<20} {algo_name:<25} "
                  f"{hv_mean:>12.4e} {hv_std:>12.4e} "
                  f"{f1_mean:>10.2f} {f2_mean:>12.1f} {archive_mean:>10.1f}")

            summary_data.append({
                'instance': instance_name,
                'algorithm': algo_name,
                'K': k,
                'hv_mean': hv_mean,
                'hv_std': hv_std,
                'f1_mean': f1_mean,
                'f2_mean': f2_mean,
                'archive_mean': archive_mean,
                'n_runs': len(valid_results)
            })

    print("=" * 120)

    # ==================================================================
    # 算法间对比分析
    # ==================================================================

    logger.info(f"\n{'='*80}")
    logger.info("算法对比分析:")
    logger.info(f"{'='*80}")

    for instance_name, k in instances:
        logger.info(f"\n--- {instance_name} (K={k}) ---")

        algo_comparison = {}
        for algo_name in algorithms:
            key = f"{instance_name}_{algo_name}"
            results = [r for r in all_results.get(key, []) if 'error' not in r]
            if results:
                algo_comparison[algo_name] = np.mean([r['hv'] for r in results])

        if len(algo_comparison) >= 2:
            sorted_algos = sorted(algo_comparison.items(),
                                 key=lambda x: x[1], reverse=True)

            logger.info("  HV排名:")
            for rank, (algo, hv) in enumerate(sorted_algos, 1):
                logger.info(f"    {rank}. {algo}: {hv:.4e}")

            # 计算相对提升
            if len(sorted_algos) >= 2:
                best_hv = sorted_algos[0][1]
                baseline_hv = sorted_algos[-1][1]
                improvement = (best_hv - baseline_hv) / baseline_hv * 100
                logger.info(f"  最优vs最差提升: {improvement:.2f}%")

    # ==================================================================
    # 保存最终结果
    # ==================================================================

    final_result_file = os.path.join(args.output_dir, 'final_summary.json')
    with open(final_result_file, 'w') as f:
        json.dump({
            'config': {
                'mode': args.mode,
                'seeds': seeds,
                'time_limit': args.time_limit,
                'algorithms': algorithms,
                'timestamp': datetime.now().isoformat()
            },
            'summary': summary_data,
            'raw_results': {k: v for k, v in all_results.items()}
        }, f, indent=2, default=str)

    logger.info(f"\n最终结果已保存至: {final_result_file}")

    # 生成可视化建议
    logger.info(f"\n下一步: 可视化脚本已准备就绪")
    logger.info(f"  python visualization/gen_moead_comparison_figures.py --input {args.output_dir}")


if __name__ == '__main__':
    main()

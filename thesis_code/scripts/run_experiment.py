"""
统一实验框架 — 所有算法入口统一为 solve()
用法:
  python run_experiment.py --dataset prodhon_n50 --algo all --time-limit 60 --seeds 42,123,456
  python run_experiment.py --dataset prodhon_n50 --instance coord50-5-2.dat --algo all
  python run_experiment.py --dataset prodhon_n50 --k 4 --algo new --time-limit 60  # K值覆盖
  python run_experiment.py --dataset 常州_n100 --algo new --time-limit 120 --seeds 42
  python run_experiment.py --dataset prodhon_n50 --algo all --batch-prodhon               # 批量:标准实例(9个)
  python run_experiment.py --dataset prodhon_n50 --algo all --batch-prodhon --robustness # 批量:b变体(9个)
  python run_experiment.py --dataset prodhon_n50 --algo all --batch-prodhon --all-instances # 批量:全部(18个)

安全机制:
  - 增量保存: 每跑完1个算法×1个seed就保存到checkpoint文件
  - 断点续跑: 重复运行同命令会自动跳过已完成的组合(--force重跑)
  - Ctrl+C保护: 捕获中断信号，保存已有结果后退出
"""
import scripts  # noqa: F401 — sets up sys.path for thesis_code imports
import os
import sys
import signal
import json
import inspect
import argparse
import time
import logging
from datetime import datetime
from typing import List, Optional, Tuple, Dict, Set

import numpy as np
import random

from utils.logging_config import setup_logging, get_logger
logger = get_logger("run_experiment")

from config import (
    PRODHON_K_MAP, CHANGZHOU_K_MAP, BARETO_K_MAP, DEFAULT_SEEDS,
    ALGO_PARAMS,
)

from utils.experiment_utils import (
    InstanceRecord, SingleRunRecord, serialize_solution,
    save_experiment_results, print_instance_summary, print_comparison_table,
    compute_hypervolume,
)

from utils.prodhon_loader import PRODHON_DIR, list_prodhon_instances, load_prodhon_instance
from utils.real_data_loader import build_lrp_from_n
from utils.barreto_loader import load_barreto_instance, BARRETO_DIR, BARRETO_INSTANCE_CONFIG

from algorithm.mo_aco_alns import MOACOAlgorithmWithALNS, AdaptiveOperatorSelector
from algorithm.ablation_d3_d10 import MOACO_D3_CTk, MOACO_D10_Pareto, MOACO_D3_D10
from algorithm.ablation_single_tau import MOACO_SingleTau_ALNS, MOACO_SingleTau
from algorithm.mo_aco import MOACOAlgorithm
from algorithm.nsga2 import GeneticAlgorithm
from algorithm.moead import MOEAD
from algorithm.improved_nsga2 import ImprovedNSGA2
from algorithm.ilp_solver import ILPExactSolver
from algorithm.mopso import MOPSO
from algorithm.spea2 import SPEA2


# ======================================================================
# 数据集加载
# ======================================================================

def list_prodhon_instances(n: int, mode: str = "standard") -> List[str]:
    """列出 Prodhon 数据集中指定 n 的实例文件名

    按 README 4.x 节分类：
    - standard: 标准实例（无b后缀），参数紧凑，用于主要性能测试
    - robustness: b变体实例（带小写b后缀），坐标完全不同，用于鲁棒性测试
    - all: 全部实例（standard + robustness）

    Args:
        n: 客户数（20/50/100）
        mode: "standard" | "robustness" | "all"

    Returns:
        匹配的 .dat 文件名列表（已排序）

    Examples:
        n=20, standard → [coord20-5-1.dat, coord20-5-2.dat]           # 2个
        n=20, robustness → [coord20-5-1b.dat, coord20-5-2b.dat]       # 2个
        n=50, standard → [coord50-5-1.dat, coord50-5-2.dat,
                          coord50-5-2BIS.dat, coord50-5-3.dat]          # 4个
        n=50, robustness → [coord50-5-1b.dat, coord50-5-2b.dat,
                             coord50-5-2bBIS.dat, coord50-5-3b.dat]     # 4个
        n=100, standard → [coord100-10-1.dat, coord100-10-2.dat,
                           coord100-10-3.dat]                           # 3个
        n=100, robustness → [coord100-10-1b.dat, coord100-10-2b.dat,
                              coord100-10-3b.dat]                       # 3个
    """
    std, rb = [], []
    for fn in sorted(os.listdir(PRODHON_DIR)):
        if fn.startswith(f"coord{n}-") and fn.endswith(".dat"):
            # b变体判定：文件名中间段（去掉前缀和.dat）包含小写'b'
            # coord50-5-1b.dat → base="5-1b" → has 'b'
            # coord50-5-2BIS.dat → base="5-2BIS" → 无小写'b'
            # coord50-5-2bBIS.dat → base="5-2bBIS" → has 'b'
            base = fn[len(f"coord{n}-"):-4]
            if 'b' in base:
                rb.append(fn)
            else:
                std.append(fn)

    if mode == "standard":
        return std
    elif mode == "robustness":
        return rb
    elif mode == "all":
        return std + rb
    else:
        raise ValueError(f"Unknown mode: {mode}")


def get_problem(name: str, instance_file: Optional[str] = None,
                k_override: Optional[int] = None) -> Tuple:
    """构建问题实例，返回 (problem, k)

    Args:
        name: 数据集名称，如 'prodhon_n50', '常州_n100'
        instance_file: Prodhon 具体实例文件名（如 'coord50-5-2.dat'），
                       为 None 时默认取第一个标准实例
        k_override: 手动覆盖 K 值（用于敏感性分析），为 None 时使用 config 映射
    """
    if name.startswith("prodhon"):
        n = int(name.split("_")[1].lstrip("n"))
        k = k_override if k_override is not None else PRODHON_K_MAP[n]

        # 确定加载哪个文件
        fn = instance_file
        if fn is None:
            # 默认取第一个标准实例
            std_files = list_prodhon_instances(n, mode="standard")
            if not std_files:
                raise FileNotFoundError(f"No standard Prodhon file for n={n}")
            fn = std_files[0]

        logging.getLogger("utils.prodhon_loader").setLevel(logging.WARNING)
        prob = load_prodhon_instance(os.path.join(PRODHON_DIR, fn))
        logging.getLogger("utils.prodhon_loader").setLevel(logging.NOTSET)
        return prob, k, fn

    elif name.startswith("常州"):
        n = int(name.split("_")[1].lstrip("n"))
        k = k_override if k_override is not None else CHANGZHOU_K_MAP[n]
        return build_lrp_from_n(n), k, f"常州_n{n}"

    elif name.startswith("barreto_"):
        fname = name.replace("barreto_", "")
        if fname not in BARRETO_INSTANCE_CONFIG:
            raise ValueError(f"Unknown Barreto instance: {fname}. Available: {list(BARRETO_INSTANCE_CONFIG.keys())}")
        k = k_override if k_override is not None else BARETO_K_MAP[fname]
        filepath = os.path.join(BARRETO_DIR, fname + ".dat")
        prob = load_barreto_instance(filepath, seed=42)
        return prob, k, fname

    else:
        raise ValueError(f"Unknown dataset: {name}")


# ======================================================================
# 算法注册表
# ======================================================================

def get_algorithm_class(name: str):
    """按名称获取算法类"""
    if name in ("new", "old", "old_nowd"):
        if name == "old_nowd":
            class MOACOOldNoWD(MOACOAlgorithmWithALNS):
                @property
                def _algo_label(self):
                    return "ACO-ALNS(noWD)"
            return MOACOOldNoWD
        return MOACOAlgorithmWithALNS
    elif name in ("ablation_d3", "ablation_d10", "ablation_both"):
        if name == "ablation_d3":
            return MOACO_D3_CTk
        elif name == "ablation_d10":
            return MOACO_D10_Pareto
        else:
            return MOACO_D3_D10
    elif name == "ablation_v3":
        return MOACO_SingleTau_ALNS
    elif name == "ablation_v4":
        return MOACO_SingleTau
    elif name == "moaco":
        return MOACOAlgorithm
    elif name == "nsga2":
        return GeneticAlgorithm
    elif name == "moead":
        return MOEAD
    elif name == "improved_nsga2":
        return ImprovedNSGA2
    elif name == "ilp":
        return ILPExactSolver
    elif name == "mopso":
        return MOPSO
    elif name == "spea2":
        return SPEA2
    else:
        raise ValueError(f"Unknown algorithm: {name}")


ALGO_LABELS = {
    "new": "ACO-ALNS",
    "old": "ACO-ALNS",
    "old_nowd": "ACO-ALNS(noWD)",
    "ablation_d3": "D3-CT_k",
    "ablation_d10": "D10-Pareto",
    "ablation_both": "D3+D10",
    "ablation_v3": "V3:Single-τ+ALNS",
    "ablation_v4": "V4:Single-τ",
    "moaco": "MO-ACO",
    "nsga2": "NSGA-II",
    "moead": "MOEA/D",
    "improved_nsga2": "Improved-NSGA-II",
    "ilp": "ILP(Gurobi)",
    "mopso": "MOPSO",
    "spea2": "SPEA2",
}


# HV 参考点 — 统一从 config.py 读取，避免重复定义
# 参考点值: config.HV_REFERENCE = (452000.0, 630.0)
# 基于全部历史实验最差解×1.5安全系数，保证跨实验 HV 单调可比


def get_hv_ref() -> tuple:
    """返回固定的全局 HV 参考点，直接引用 config.HV_REFERENCE。"""
    from config import HV_REFERENCE
    return HV_REFERENCE


# ======================================================================
# 运行单个实验
# ======================================================================

def run_single(algo_class, prob, k, time_limit, seed, run_id=0,
               algo_name: str = "", param_overrides: Optional[dict] = None):
    """运行单次实验，返回 SingleRunRecord（含完整Pareto解集 + HV + gen_log）
    
    Args:
        param_overrides: 覆盖 ALGO_PARAMS 中默认值的参数字典（用于田口实验等场景）
    """
    np.random.seed(seed)
    random.seed(seed)
    # 只传算法构造函数实际接受的参数
    sig = inspect.signature(algo_class.__init__)
    valid_params = set()
    has_kwargs = False
    for p_name, p in sig.parameters.items():
        if p_name == 'self':
            continue
        valid_params.add(p_name)
        if p.kind == inspect.Parameter.VAR_KEYWORD:
            has_kwargs = True
    init_kwargs = {}
    if 'problem' in valid_params:
        init_kwargs['problem'] = prob
    if ('n_airports_open' in valid_params) or has_kwargs:
        init_kwargs['n_airports_open'] = k
    if ('time_limit' in valid_params) or has_kwargs:
        init_kwargs['time_limit'] = time_limit
    if ('random_seed' in valid_params) or has_kwargs:
        init_kwargs['random_seed'] = seed

    # 从 config.py 获取算法推荐参数 — 传递所有有效参数
    algo_defaults = ALGO_PARAMS.get(algo_name, {})
    for param_key, param_val in algo_defaults.items():
        if (param_key in valid_params) or has_kwargs:
            init_kwargs[param_key] = param_val
    
    # param_overrides 最后覆盖，优先级最高
    if param_overrides:
        for param_key, param_val in param_overrides.items():
            if (param_key in valid_params) or has_kwargs:
                init_kwargs[param_key] = param_val
    algo = algo_class(**init_kwargs)
    t0 = time.time()
    archive = algo.solve()
    elapsed = time.time() - t0

    # 序列化所有 archive 解
    solutions = [serialize_solution(sol, prob) for sol in archive]
    feas = [s for s in solutions if s.feasible]

    best_f1 = min((s.f1 for s in feas), default=float('inf'))
    best_f2 = min((s.f2 for s in feas), default=float('inf'))

    # 找最优距离解对应的 C_max，和最优 C_max 解对应的距离
    best_f1_sol = min(feas, key=lambda s: s.f1, default=None)
    best_f2_sol = min(feas, key=lambda s: s.f2, default=None)
    best_f1_f2 = best_f1_sol.f2 if best_f1_sol else float('inf')
    best_f2_f1 = best_f2_sol.f1 if best_f2_sol else float('inf')

    # 计算 HV（使用全局固定参考点）
    if feas and archive:
        hv_ref = get_hv_ref()
        # 从 archive 中取可行解计算 HV
        feas_archive = [sol for sol in archive if prob.is_solution_feasible(sol)]
        if feas_archive:
            hv = compute_hypervolume(feas_archive, hv_ref)
        else:
            hv = -1.0
    else:
        hv = -1.0

    # 收集 gen_log 和 alns_stats
    gen_log = getattr(algo, 'gen_log', [])
    alns_stats = getattr(algo, '_alns_stats', None)

    return SingleRunRecord(
        algorithm="",
        run_id=run_id,
        seed=seed,
        runtime=round(elapsed, 1),
        n_pareto=len(feas),
        best_f1=best_f1,
        best_f2=best_f2,
        best_f1_f2=best_f1_f2,
        best_f2_f1=best_f2_f1,
        all_feasible=all(s.feasible for s in solutions),
        hv=hv,
        solutions=solutions,
    ), gen_log, alns_stats


# ======================================================================
# 增量保存 & 断点续跑
# ======================================================================

# 全局中断标志
_interrupted = False

def _signal_handler(sig, frame):
    """Ctrl+C 优雅退出：设置中断标志，等当前运行完成后保存退出"""
    global _interrupted
    if _interrupted:
        # 第二次Ctrl+C，强制退出
        logger.warning("第二次中断，强制退出（未保存的结果将丢失）")
        sys.exit(1)
    _interrupted = True
    logger.warning("=" * 40)
    logger.warning("收到中断信号！等待当前运行完成后保存退出...")
    logger.warning("再次按 Ctrl+C 强制退出（不保存）")
    logger.warning("=" * 40)


def _checkpoint_path(output_dir: str, prefix: str) -> str:
    """返回固定路径的checkpoint文件（同一命令覆盖写入）"""
    os.makedirs(output_dir, exist_ok=True)
    return os.path.join(output_dir, f"{prefix}_checkpoint.json")


def _load_checkpoint(path: str) -> Dict:
    """加载checkpoint，返回已有的结果数据"""
    if not os.path.exists(path):
        return {}
    try:
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except (json.JSONDecodeError, IOError) as e:
        logger.warning("checkpoint文件损坏，将从头开始: %s", e)
        return {}


def _save_checkpoint(path: str, data: Dict):
    """增量保存checkpoint（原子写入：先写临时文件再重命名）"""
    tmp_path = path + ".tmp"
    try:
        with open(tmp_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2, default=str)
        # 原子重命名（Windows下若目标存在需先删除）
        if os.path.exists(path):
            os.remove(path)
        os.rename(tmp_path, path)
    except IOError as e:
        logger.error("保存checkpoint失败: %s", e)
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def _get_completed_keys(checkpoint_data: Dict) -> Set[str]:
    """从checkpoint中提取已完成的 (instance, algorithm, seed) 组合

    注意 InstanceRecord.to_dict() 输出 algorithms 为:
        {algo_name: [run_dict1, run_dict2, ...]}  — 直接是列表
    不是 {algo_name: {'runs': [...]}}
    """
    completed = set()
    instances = checkpoint_data.get('instances', [])
    for inst in instances:
        inst_name = inst.get('instance_name', '')
        for algo_name, algo_data in inst.get('algorithms', {}).items():
            # algo_data 直接就是 run 的列表 [run_dict, ...]
            if isinstance(algo_data, list):
                runs = algo_data
            elif isinstance(algo_data, dict):
                runs = algo_data.get('runs', [])
            else:
                continue
            for run in runs:
                seed = run.get('seed')
                if seed is not None:
                    completed.add((inst_name, algo_name, seed))
    return completed


# ======================================================================
# 运行单个实例的所有算法 × 种子组合（带增量保存）
# ======================================================================

def run_instance(prob, k, time_limit, seeds, algos_to_run,
                 instance_name: str, dataset_source: str,
                 checkpoint_path: Optional[str] = None,
                 completed_keys: Optional[Set[str]] = None,
                 meta: Optional[Dict] = None) -> InstanceRecord:
    """对单个实例运行所有算法×种子，支持增量保存和断点续跑

    Args:
        checkpoint_path: checkpoint文件路径，为None则不增量保存
        completed_keys: 已完成的(inst_name, algo_label, seed)集合，用于跳过
        meta: 实验元数据，用于checkpoint保存
    """
    global _interrupted

    if completed_keys is None:
        completed_keys = set()

    inst = InstanceRecord(
        instance_name=instance_name,
        dataset_source=dataset_source,
        n_tasks=prob.n_tasks,
        n_airports=prob.n_airports,
        K=k,
        time_limit=time_limit,
    )

    total_runs = len(algos_to_run) * len(seeds)
    done_runs = 0
    skipped_runs = 0

    for algo_name in algos_to_run:
        if _interrupted:
            logger.warning("中断标志已设置，跳过剩余算法")
            break

        algo_cls = get_algorithm_class(algo_name)
        label = ALGO_LABELS.get(algo_name, algo_name)
        logger.info(">>> %s", label)

        for run_id, seed in enumerate(seeds):
            if _interrupted:
                logger.warning("中断标志已设置，跳过剩余seed")
                break

            # 断点续跑：跳过已完成的组合
            key = (instance_name, label, seed)
            if key in completed_keys:
                skipped_runs += 1
                done_runs += 1
                logger.info("  Seed %d: 已有结果，跳过 [%d/%d]", seed, done_runs, total_runs)
                continue

            record, gen_log, alns_stats = run_single(
                algo_cls, prob, k, time_limit, seed, run_id,
                algo_name=algo_name)
            record.algorithm = label
            record.gen_log = gen_log
            record.alns_stats = alns_stats
            inst.add_run(label, record)
            done_runs += 1

            feas = [s for s in record.solutions if s.feasible]
            logger.info("  Seed %d: dist=%.1fkm, Cmax=%.1fmin, Pareto=%d, HV=%.0f [%d/%d]",
                       seed, record.best_f1 / 1000, record.best_f2, record.n_pareto, record.hv,
                       done_runs, total_runs)

            # ===== 增量保存：每跑完1个run就保存 =====
            if checkpoint_path:
                _incremental_save(checkpoint_path, inst, instance_name, meta)

    if skipped_runs > 0:
        logger.info("跳过 %d 个已完成的组合", skipped_runs)

    return inst


def _incremental_save(checkpoint_path: str, current_inst: InstanceRecord,
                      instance_name: str, meta: Optional[Dict]):
    """增量保存：更新checkpoint文件中对应instance的数据"""
    # 加载当前checkpoint
    data = _load_checkpoint(checkpoint_path)

    # 确保基本结构
    if 'instances' not in data:
        data['instances'] = []
    if meta:
        data['meta'] = meta
    data['last_update'] = datetime.now().isoformat()

    # 找到或创建对应instance
    inst_dicts = data['instances']
    target_idx = None
    for i, inst_d in enumerate(inst_dicts):
        if inst_d.get('instance_name') == instance_name:
            target_idx = i
            break

    # 用当前InstanceRecord覆盖（已包含所有已跑完的run）
    inst_dict = current_inst.to_dict()
    if target_idx is not None:
        inst_dicts[target_idx] = inst_dict
    else:
        inst_dicts.append(inst_dict)

    _save_checkpoint(checkpoint_path, data)


# ======================================================================
# 主程序
# ======================================================================

def main():
    parser = argparse.ArgumentParser(description="Unified Experiment Framework")
    parser.add_argument("--dataset", default="prodhon_n50",
                        help="数据集: prodhon_n20/n50/n100, 常州_n40/n80/n100")
    parser.add_argument("--instance", default=None,
                        help="Prodhon具体实例文件名（如 coord50-5-2.dat）")
    parser.add_argument("--batch-prodhon", action="store_true",
                        help="批量跑同一n的所有Prodhon实例（默认:标准实例，配合--robustness跑b变体，配合--all-instances跑全部）")
    parser.add_argument("--robustness", action="store_true",
                        help="只跑b变体实例（坐标不同，用于鲁棒性测试）")
    parser.add_argument("--all-instances", action="store_true",
                        help="跑全部Prodhon实例（标准 + b变体鲁棒性）")
    parser.add_argument("--k", type=int, default=None,
                        help="手动覆盖K值（用于敏感性分析），默认使用config映射")
    parser.add_argument("--algo", default="both",
                        help="'new', 'old', 'both', 'all', 或逗号分隔的算法名")
    parser.add_argument("--time-limit", type=int, default=60)
    parser.add_argument("--seeds", default="42,123,456",
                        help=f"随机种子，逗号分隔 (默认: {','.join(map(str, DEFAULT_SEEDS))})")
    parser.add_argument("--output", default=None)
    parser.add_argument("--log-level", default="INFO",
                        help="日志级别: DEBUG/INFO/WARNING/ERROR")
    parser.add_argument("--log-file", default=None,
                        help="日志文件路径 (可选, 记录DEBUG级别)")
    parser.add_argument("--force", action="store_true",
                        help="强制重跑，忽略已有checkpoint（断点续跑时默认跳过已完成组合）")
    args = parser.parse_args()

    # 初始化日志系统
    setup_logging(level=args.log_level, file=args.log_file)

    # 注册Ctrl+C信号处理
    signal.signal(signal.SIGINT, _signal_handler)

    seeds = [int(s) for s in args.seeds.split(",")]

    # 解析算法列表
    if args.algo == "both":
        algos_to_run = ["new", "old"]
    elif args.algo == "all":
        algos_to_run = ["new", "moaco", "nsga2", "moead", "improved_nsga2", "mopso", "spea2"]
    elif "," in args.algo:
        algos_to_run = [a.strip() for a in args.algo.split(",")]
    else:
        algos_to_run = [args.algo]

    # 推断数据集来源
    dataset_source = "prodhon" if args.dataset.startswith("prodhon") else "changzhou"

    # 构建要运行的实例列表
    instances_to_run = []  # [(problem, k, instance_name)]

    if args.batch_prodhon and args.dataset.startswith("prodhon"):
        # 确定批量模式
        if args.all_instances:
            mode = "all"
            mode_label = "全部(标准+鲁棒性)"
        elif args.robustness:
            mode = "robustness"
            mode_label = "鲁棒性(b变体)"
        else:
            mode = "standard"
            mode_label = "标准"

        n = int(args.dataset.split("_")[1].lstrip("n"))
        files = list_prodhon_instances(n, mode=mode)
        if not files:
            logger.error("No Prodhon instances for n=%d, mode=%s", n, mode)
            return
        logger.info("批量模式: %s, 找到 %d 个实例 for n=%d", mode_label, len(files), n)
        for fn in files:
            prob, k, _ = get_problem(args.dataset, instance_file=fn, k_override=args.k)
            inst_name = fn.replace(".dat", f"_K{k}")
            instances_to_run.append((prob, k, inst_name))

    else:
        # 单实例模式
        prob, k, fn = get_problem(args.dataset, instance_file=args.instance,
                                   k_override=args.k)
        if args.dataset.startswith("prodhon"):
            inst_name = fn.replace(".dat", f"_K{k}") if fn else f"{args.dataset}_K{k}"
        else:
            inst_name = f"{args.dataset}_K{k}"
        instances_to_run.append((prob, k, inst_name))

    # ===== Checkpoint: 断点续跑 =====
    output_dir = args.output or "results"
    ckpt_prefix = f"exp_{args.dataset}"
    ckpt_file = _checkpoint_path(output_dir, ckpt_prefix)
    completed_keys = set()

    if not args.force and os.path.exists(ckpt_file):
        ckpt_data = _load_checkpoint(ckpt_file)
        completed_keys = _get_completed_keys(ckpt_data)
        if completed_keys:
            logger.info("发现checkpoint: %s, 已完成 %d 个组合，将跳过",
                       ckpt_file, len(completed_keys))
        else:
            logger.info("checkpoint为空或无效，从头开始")
    elif args.force:
        logger.info("--force: 忽略已有checkpoint，从头跑")
        if os.path.exists(ckpt_file):
            os.remove(ckpt_file)
            logger.info("已删除旧checkpoint: %s", ckpt_file)

    # 实验元数据（用于checkpoint）
    extra_meta = {
        "dataset": args.dataset,
        "seeds": seeds,
        "algorithm_args": algos_to_run,
        "k_override": args.k,
        "instance_file": args.instance,
        "batch_prodhon": args.batch_prodhon,
        "robustness": args.robustness,
        "all_instances": args.all_instances,
    }

    # ===== 从checkpoint恢复已跑完的InstanceRecord =====
    all_instances = []
    if completed_keys and not args.force:
        # 恢复checkpoint中已有instance的数据
        ckpt_data = _load_checkpoint(ckpt_file)
        for inst_d in ckpt_data.get('instances', []):
            # 反序列化 InstanceRecord（简化：直接重建）
            inst_name_ck = inst_d.get('instance_name', '')
            # 只有当这个instance还在待跑列表中才恢复
            matching = [p for p in instances_to_run if p[2] == inst_name_ck]
            if matching:
                # 恢复已有数据：用 InstanceRecord 存放已有run
                inst = InstanceRecord(
                    instance_name=inst_d.get('instance_name', ''),
                    dataset_source=inst_d.get('dataset_source', ''),
                    n_tasks=inst_d.get('n_tasks', 0),
                    n_airports=inst_d.get('n_airports', 0),
                    K=inst_d.get('K', 0),
                    time_limit=inst_d.get('time_limit', 0),
                )
                # 恢复已有算法结果
                for algo_name_ck, algo_data in inst_d.get('algorithms', {}).items():
                    # algo_data 直接就是 run 列表 [run_dict, ...]
                    if isinstance(algo_data, list):
                        run_list = algo_data
                    elif isinstance(algo_data, dict):
                        run_list = algo_data.get('runs', [])
                    else:
                        continue
                    for run_data in run_list:
                        # 从dict重建SingleRunRecord
                        record = SingleRunRecord(
                            algorithm=run_data.get('algorithm', algo_name_ck),
                            run_id=run_data.get('run_id', 0),
                            seed=run_data.get('seed', 0),
                            runtime=run_data.get('runtime', 0),
                            n_pareto=run_data.get('n_pareto', 0),
                            best_f1=run_data.get('best_f1', float('inf')),
                            best_f2=run_data.get('best_f2', float('inf')),
                            best_f1_f2=run_data.get('best_f1_f2', float('inf')),
                            best_f2_f1=run_data.get('best_f2_f1', float('inf')),
                            all_feasible=run_data.get('all_feasible', False),
                            hv=run_data.get('hv', -1.0),
                            solutions=[],  # checkpoint不恢复完整解集（太大）
                            gen_log=run_data.get('gen_log', []),
                            alns_stats=run_data.get('alns_stats'),
                        )
                        inst.add_run(algo_name_ck, record)
                all_instances.append(inst)

    # ===== 运行所有实例 =====
    for prob, k, inst_name in instances_to_run:
        if _interrupted:
            logger.warning("中断标志已设置，跳过剩余实例")
            break

        logger.info("=" * 60)
        logger.info("Instance: %s (n=%d, K=%d, %d candidates)",
                    inst_name, prob.n_tasks, k, prob.n_airports)
        logger.info("Algorithms: %s | Seeds: %s | Time limit: %ds",
                    algos_to_run, args.seeds, args.time_limit)
        logger.info("=" * 60)

        # 检查是否已有部分恢复的instance
        existing_inst = None
        for prev_inst in all_instances:
            if prev_inst.instance_name == inst_name:
                existing_inst = prev_inst
                break

        if existing_inst is not None:
            # 继续跑这个instance中未完成的算法×seed
            inst = run_instance(prob, k, args.time_limit, seeds, algos_to_run,
                               inst_name, dataset_source,
                               checkpoint_path=ckpt_file,
                               completed_keys=completed_keys,
                               meta=extra_meta)
            # 合并恢复的和新跑的结果
            # 注意：run_instance会重新add_run，但已跳过的不会重复
            # 需要把恢复的run也加进去（solutions等）
            # 简化：直接用run_instance返回的（它跳过了已有的，但已有run不在里面）
            # 所以需要合并
            for algo_label, runs in existing_inst.algorithms.items():
                if algo_label not in inst.algorithms:
                    inst.algorithms[algo_label] = runs
                else:
                    # 合并：把恢复的runs加进去（按seed去重）
                    existing_seeds = {r.seed for r in inst.algorithms[algo_label]}
                    for r in runs:
                        if r.seed not in existing_seeds:
                            inst.algorithms[algo_label].append(r)
            # 替换all_instances中的记录
            all_instances = [inst if i.instance_name == inst_name else i
                           for i in all_instances]
        else:
            inst = run_instance(prob, k, args.time_limit, seeds, algos_to_run,
                               inst_name, dataset_source,
                               checkpoint_path=ckpt_file,
                               completed_keys=completed_keys,
                               meta=extra_meta)
            all_instances.append(inst)

        print_instance_summary(inst)

    # ===== 最终保存（带时间戳的正式文件） =====
    abs_path = save_experiment_results(all_instances, output_dir=output_dir,
                                        prefix=f"exp_{args.dataset}",
                                        extra_meta=extra_meta)
    logger.info("最终结果已保存: %s", abs_path)

    # 清理checkpoint（跑完了就不需要了）
    if os.path.exists(ckpt_file) and not _interrupted:
        os.remove(ckpt_file)
        logger.info("checkpoint已清理: %s", ckpt_file)

    if _interrupted:
        logger.warning("实验被中断，已有结果已保存到: %s", ckpt_file)
    else:
        logger.info("全部实验完成！")

    logger.info("=" * 60)


if __name__ == "__main__":
    main()

"""
utils — 工具模块
==================

公共接口:
    - problem.py          LRPProblem, LRPSolution, TaskPoint, CandidateAirport, UAV, Objectives
    - prodhon_loader.py   load_prodhon_instance, parse_prodhon_file
    - real_data_loader.py load_changzhou_csv, build_lrp_from_csv, build_lrp_from_n
    - experiment_utils.py InstanceRecord, SingleRunRecord, ParetoSolutionRecord
    - result_visualizer.py ResultVisualizer
    - logging_config.py   setup_logging, get_logger
"""

__all__ = [
    # 问题定义
    "Objectives", "TaskPoint", "CandidateAirport", "UAV", "LRPSolution", "LRPProblem",
    # 数据加载
    "load_prodhon_instance", "parse_prodhon_file",
    "load_changzhou_csv", "build_lrp_from_csv", "build_lrp_from_n",
    # 实验工具
    "InstanceRecord", "SingleRunRecord", "ParetoSolutionRecord",
    "serialize_solution", "save_experiment_results", "load_experiment_results",
    "print_instance_summary", "print_comparison_table",
    # 可视化
    "ResultVisualizer",
    # 日志
    "setup_logging", "get_logger",
]


def __getattr__(name: str):
    """延迟导入工具模块（按需加载）"""
    _mapping = {
        # problem.py
        "Objectives": "utils.problem",
        "TaskPoint": "utils.problem",
        "CandidateAirport": "utils.problem",
        "UAV": "utils.problem",
        "LRPSolution": "utils.problem",
        "LRPProblem": "utils.problem",
        # prodhon_loader.py
        "load_prodhon_instance": "utils.prodhon_loader",
        "parse_prodhon_file": "utils.prodhon_loader",
        # real_data_loader.py
        "load_changzhou_csv": "utils.real_data_loader",
        "build_lrp_from_csv": "utils.real_data_loader",
        "build_lrp_from_n": "utils.real_data_loader",
        # experiment_utils.py
        "InstanceRecord": "utils.experiment_utils",
        "SingleRunRecord": "utils.experiment_utils",
        "ParetoSolutionRecord": "utils.experiment_utils",
        "serialize_solution": "utils.experiment_utils",
        "save_experiment_results": "utils.experiment_utils",
        "load_experiment_results": "utils.experiment_utils",
        "print_instance_summary": "utils.experiment_utils",
        "print_comparison_table": "utils.experiment_utils",
        # result_visualizer.py
        "ResultVisualizer": "utils.result_visualizer",
        # logging_config.py
        "setup_logging": "utils.logging_config",
        "get_logger": "utils.logging_config",
    }
    if name in _mapping:
        import importlib
        mod = importlib.import_module(_mapping[name])
        return getattr(mod, name)
    raise AttributeError(f"module 'utils' has no attribute {name}")

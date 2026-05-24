"""
统一日志配置模块
================

提供项目范围内一致的日志格式和级别控制。

用法：
  from utils.logging_config import get_logger
  logger = get_logger(__name__)

日志级别规范：
  - DEBUG:  算法内部细节（信息素值、启发式值、ALNS每步结果等）
  - INFO:   运行流程（启动、完成、每代/每N代进度、摘要输出）
  - WARNING: 非致命问题（时间接近上限、某些种子结果不佳等）
  - ERROR:  错误但可恢复（某次运行失败、文件读写错误等）
  - CRITICAL: 致命错误（程序无法继续）

命令行控制：
  export LOG_LEVEL=DEBUG          # 所有模块输出DEBUG
  export LOG_LEVEL=INFO,algorithm=DEBUG  # 全局INFO，algorithm模块DEBUG

  Windows:
  set LOG_LEVEL=DEBUG
  set LOG_LEVEL=INFO,algorithm=DEBUG
"""
import logging
import os
import sys
import io

# 日志格式
_FORMAT = "%(asctime)s | %(levelname)-5s | %(name)-20s | %(message)s"
_DATE_FORMAT = "%H:%M:%S"


def _resolve_level(raw: str) -> int:
    """将字符串解析为logging级别"""
    mapping = {
        "CRITICAL": logging.CRITICAL,
        "ERROR": logging.ERROR,
        "WARNING": logging.WARNING,
        "WARN": logging.WARNING,
        "INFO": logging.INFO,
        "DEBUG": logging.DEBUG,
    }
    return mapping.get(raw.upper(), logging.INFO)


def _parse_env_config(env_str: str):
    """解析 LOG_LEVEL 环境变量，返回 {logger_name: level} 映射"""
    if not env_str:
        return {}
    parts = [p.strip() for p in env_str.split(",")]
    config = {}
    for part in parts:
        if "=" in part:
            name, level = part.split("=", 1)
            config[name.strip()] = _resolve_level(level.strip())
        else:
            config["root"] = _resolve_level(part.strip())
    return config


def setup_logging(level: str = "INFO", console: bool = True, file: str = None):
    """初始化全局日志系统

    Args:
        level: 默认日志级别 (DEBUG/INFO/WARNING/ERROR)
        console: 是否输出到控制台
        file: 日志文件路径 (None则不写文件)
    """
    # 从环境变量覆盖
    env_config = _parse_env_config(os.environ.get("LOG_LEVEL", ""))
    root_level = env_config.get("root", _resolve_level(level))

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.DEBUG)  # 让所有handler自行过滤

    # 清除旧handler（避免重复添加）
    root_logger.handlers.clear()

    # 控制台handler
    if console:
        console_handler = logging.StreamHandler(sys.stdout)
        # 修复Windows编码问题
        if sys.platform == "win32":
            try:
                sys.stdout.reconfigure(encoding="utf-8")
                sys.stderr.reconfigure(encoding="utf-8")
            except Exception:
                pass
        console_handler.setLevel(root_level)
        console_handler.setFormatter(logging.Formatter(_FORMAT, _DATE_FORMAT))
        root_logger.addHandler(console_handler)

    # 文件handler（始终DEBUG级别，便于事后排查）
    if file:
        os.makedirs(os.path.dirname(file) or ".", exist_ok=True)
        file_handler = logging.FileHandler(file, encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(logging.Formatter(_FORMAT, _DATE_FORMAT))
        root_logger.addHandler(file_handler)

    # 按模块设置级别
    for name, lvl in env_config.items():
        if name == "root":
            continue
        logging.getLogger(name).setLevel(lvl)

    # 抑制第三方库的噪音
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    logging.getLogger("PIL").setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    """获取命名的logger实例

    Args:
        name: 通常用 __name__

    Returns:
        logging.Logger 实例
    """
    return logging.getLogger(name)

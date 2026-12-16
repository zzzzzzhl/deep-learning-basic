import logging
from pathlib import Path

import yaml
from core.config import get_run_config


def log_run_config(logger, config, device, checkpoint_path = None):
    """
        将本次实验配置写入日志文件，终端只显示实际设备和评估权重
    """
    logger.info(f"运行设备：{device}")
    if checkpoint_path is not None:
        logger.info(f"评估权重：{Path(checkpoint_path).resolve()}")

    if config is not None:
        config = get_run_config(config)
        content = yaml.safe_dump(config, allow_unicode = True, sort_keys = False)
        logger.info("本次运行配置：\n%s", content.rstrip(), extra = {"file_only": True})


def get_logger(name = "train", log_file = None):
    # 不同任务使用独立的文件处理器。
    """
        全局对象的日志
    """
    if log_file:
        name = f"{name}.{Path(log_file).resolve()}"
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(message)s"
    )

    # 控制台输出
    console = logging.StreamHandler()
    if log_file:
        console.addFilter(lambda record: not getattr(record, "file_only", False))
    console.setFormatter(formatter)
    logger.addHandler(console)

    # 文件输出
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        file = logging.FileHandler(log_file, encoding="utf-8")
        file.setFormatter(formatter)
        logger.addHandler(file)

    return logger

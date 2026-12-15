import logging
from pathlib import Path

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
    console.setFormatter(formatter)
    logger.addHandler(console)

    # 文件输出
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        file = logging.FileHandler(log_file, encoding="utf-8")
        file.setFormatter(formatter)
        logger.addHandler(file)

    return logger

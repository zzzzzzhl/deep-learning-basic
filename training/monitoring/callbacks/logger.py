import logging
import inspect
from pathlib import Path

import yaml
from core import Config, MODELS, MODULES, LOSSES, SPLITTERS
from core.builder import merge_component_config


"""
—————————————————————————————————————————— 日志创建与实验记录 ——————————————————————————————————————————
"""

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
        console.addFilter(lambda record: not getattr(record, "file_only", False))
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        file = logging.FileHandler(log_file, encoding="utf-8")
        file.setFormatter(formatter)
        logger.addHandler(file)

    return logger


def log_run_config(logger, config, device, checkpoint_path = None):
    """
        将本次实验配置写入日志文件，终端只显示实际设备和评估权重
    """
    logger.info(f"运行设备：{device}")
    if checkpoint_path is not None:
        logger.info(f"评估权重：{Path(checkpoint_path).resolve()}")

    if config is not None:
        config = _run_config(config)
        content = yaml.safe_dump(config, allow_unicode = True, sort_keys = False)
        logger.info("本次运行配置：\n%s", content.rstrip(), extra = {"file_only": True})


"""
—————————————————————————————————————————— 日志配置展开 ——————————————————————————————————————————
"""

def _run_config(config):
    """
        记录本次运行使用的配置，不改动用户传入的参数
    """
    result = {}
    for key, value in config.items():
        if key == "models":
            result[key] = {}
            for name, model in value.items():
                result[key][name] = _expand_modules(model, MODELS)
        else:
            result[key] = Config.copy_config(value)

    splitter = result.get("data", {}).get("splitter")
    if isinstance(splitter, (str, dict)):
        result["data"]["splitter"] = _function_config(splitter, SPLITTERS)
    if result.get("loss"):
        result["loss"] = _function_config(result["loss"], LOSSES)
    return result


def _function_config(config, registry):
    """
        记录损失函数和数据划分函数声明的默认参数
    """
    if isinstance(config, str):
        config = {"type": config}
    component = registry.get(config["type"])
    if inspect.isfunction(component):
        for name, param in inspect.signature(component).parameters.items():
            if param.default is not inspect.Parameter.empty:
                config.setdefault(name, param.default)
    return config


def _expand_modules(config, registry = MODULES):
    """
        先展开模型预设，再逐层展开网络块的默认参数
    """
    if isinstance(config, list):
        result = []
        for item in config:
            result.append(_expand_modules(item))
        return result

    if isinstance(config, dict):
        name = config.get("type")
        defaults = {}
        if name in registry:
            defaults = getattr(registry.get(name), "default_config", {})

        result = merge_component_config(defaults, config)
        for key, value in result.items():
            result[key] = _expand_modules(value)
        return result

    return config

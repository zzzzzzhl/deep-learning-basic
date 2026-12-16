"""
    这个参数group就代表注册的类别比如modules类，losses类，
    注册的表在register.py文件中
"""

from copy import deepcopy
from pathlib import Path

import yaml

"""
—————————————————————————————————————————— 读取默认的配置参数 ————————————————————————————————————————
"""

def _read_yaml(path):
    with path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not config:
        return {}
    return config


_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_DEFAULTS_PATH = _PROJECT_ROOT / "configs/defaults.yaml"
_DEFAULTS = _read_yaml(_DEFAULTS_PATH)

def get_defaults(group, name=None):
    """
        用于获取默认配置
    """
    values = _DEFAULTS.get(group, {})
    if name is not None:
        values = values.get(name, {})
    return deepcopy(values)

"""
—————————————————————————————————————————— 加载配置参数 ————————————————————————————————————————
"""

def merge_config(defaults, overrides):
    """
        递归合并配置参数
    """
    if not isinstance(defaults, dict) or not isinstance(overrides, dict):
        return deepcopy(overrides)

    if "type" in defaults and "type" in overrides:
        if defaults["type"] != overrides["type"]:
            return deepcopy(overrides)

    result = deepcopy(defaults)
    for key, value in overrides.items():
        default_value = defaults.get(key)
        result[key] = merge_config(default_value, value)
    return result


def component_config(group, config):
    """
        融合输入的配置和默认的配置
    """
    if isinstance(config, str):
        config = {"type": config}

    defaults = get_defaults(group, config["type"])
    return merge_config(defaults, config)

def _with_default_callbacks(items):
    """
        自动补齐用户没有配置的默认回调
    """
    callbacks = list(items or [])
    names = set()
    for item in callbacks:
        names.add(item["type"])

    for item in get_defaults("experiment", "callbacks"):
        if item["type"] in names:
            continue
        if item["type"] == "logger":
            callbacks.insert(0, item)
        else:
            callbacks.append(item)

    return callbacks


def _load_callbacks(items, directory):
    """
        加载回调函数
    """
    path_keys = {
        "logger": "log_file",
        "checkpoint": "save_dir",
        "feature_map": "save_dir",
    }

    result = []
    for item in _with_default_callbacks(items):
        callback = component_config("callbacks", item)
        if not callback.pop("enabled", True):
            continue

        key = path_keys.get(callback["type"])
        if key is not None and callback.get(key) is not None:
            callback[key] = str(directory / callback[key])

        result.append(callback)
    return result

"""
—————————————————————————————————————————— 读取传入的配置 ————————————————————————————————————————
"""

def load_config(config_path):
    path = Path(config_path).resolve()
    experiment_defaults = get_defaults("experiment")
    user_config = _read_yaml(path)
    config = merge_config(experiment_defaults, user_config)

    callbacks = config.get("callbacks")
    config["callbacks"] = _load_callbacks(callbacks, path.parent)
    return config


"""
—————————————————————————————————————————— 运行配置记录 ————————————————————————————————————————
"""

def _expand_module_defaults(value):
    """
        展开模型中各个网络块的默认参数，只处理用于记录日志的配置副本
    """
    if isinstance(value, list):
        for index, item in enumerate(value):
            value[index] = _expand_module_defaults(item)

    elif isinstance(value, dict):
        if value.get("type") in _DEFAULTS["modules"]:
            value = component_config("modules", value)

        for key, item in value.items():
            value[key] = _expand_module_defaults(item)

    return value


def get_run_config(config):
    """
        补齐构建组件时才读取的默认参数，不改变模型构建过程
    """
    result = deepcopy(config)
    groups = {
        "data_module": "data_modules",
        "optimizer": "optimizers",
        "scheduler": "schedulers",
        "loss": "losses"
    }

    for key, group in groups.items():
        if result.get(key) is not None:
            result[key] = component_config(group, result[key])

    for name, model in result.get("models", {}).items():
        model = component_config("models", model)
        result["models"][name] = _expand_module_defaults(model)

    return result

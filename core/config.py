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

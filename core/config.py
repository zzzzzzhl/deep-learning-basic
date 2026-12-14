from copy import deepcopy
from pathlib import Path

import yaml


def _read_yaml(path):
    with path.open(encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


_DEFAULTS = _read_yaml(Path(__file__).resolve().parents[1] / "configs/defaults.yaml")


def merge_config(defaults, overrides):
    """递归合并字典。显式的 null、列表和标量整体覆盖原值。"""
    if not isinstance(defaults, dict) or not isinstance(overrides, dict):
        return deepcopy(overrides)

    # 例如 LeakyReLU 切换到 ReLU 时，不能把 negative_slope 传给新组件。
    if "type" in defaults and overrides.get("type", defaults["type"]) != defaults["type"]:
        return deepcopy(overrides)

    result = deepcopy(defaults)
    for key, value in overrides.items():
        result[key] = merge_config(defaults.get(key), value)
    return result


def get_defaults(group, name=None):
    """返回独立副本，避免一个实验改动另一个实验的默认值。"""
    values = _DEFAULTS.get(group, {})
    if name is not None:
        values = values.get(name, {})
    return deepcopy(values)


def component_config(group, config):
    """按注册器分组和 type 补全参数，未配置默认值的组件保持原样。"""
    if isinstance(config, str):
        config = {"type": config}
    defaults = _DEFAULTS.get(group, {}).get(config["type"], {})
    return merge_config(defaults, config) if defaults else config.copy()


def _model_modules(value):
    """处理模型内部的 stem、残差块、列表形式的 backbone 和 head。"""
    if isinstance(value, list):
        return [_model_modules(item) for item in value]
    if not isinstance(value, dict):
        return value
    if value.get("type") in _DEFAULTS["modules"]:
        value = component_config("modules", value)
    return {key: _model_modules(item) for key, item in value.items()}


def _load_callbacks(items, directory):
    callbacks = list(items or [])
    # 同名回调由实验覆盖，未指定的默认回调仍启用。
    names = {item["type"] for item in callbacks}
    for item in _DEFAULTS["experiment"]["callbacks"]:
        if item["type"] not in names:
            if item["type"] == "logger":
                callbacks.insert(0, item)
            else:
                callbacks.append(item)

    result = []
    for item in callbacks:
        callback = component_config("callbacks", item)
        if not callback.pop("enabled", True):
            continue
        key = {"logger": "log_file", "checkpoint": "save_dir"}.get(callback["type"])
        if key and callback.get(key) is not None:
            callback[key] = str(directory / callback[key])
        result.append(callback)
    return result


def load_config(config_path):
    """读取实验配置，合并框架默认值，并按实验目录解析回调输出路径。"""
    path = Path(config_path).resolve()
    config = merge_config(_DEFAULTS["experiment"], _read_yaml(path))

    for name, model in config.get("models", {}).items():
        model = component_config("models", model)
        config["models"][name] = {key: _model_modules(value) for key, value in model.items()}

    for key, group in (("data_module", "data_modules"), ("optimizer", "optimizers"),
                       ("loss", "losses"), ("scheduler", "schedulers")):
        if config.get(key) is not None:
            config[key] = component_config(group, config[key])

    config["callbacks"] = _load_callbacks(config.get("callbacks"), path.parent)
    return config

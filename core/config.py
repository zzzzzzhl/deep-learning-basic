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
        return yaml.safe_load(file) or {}


_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_DEFAULTS_PATH = _PROJECT_ROOT / "configs/defaults.yaml"
_DEFAULTS = _read_yaml(_DEFAULTS_PATH)


"""
—————————————————————————————————————————— 加载配置参数 ————————————————————————————————————————
"""

def merge_config(defaults, overrides):
    """
        递归合并配置参数
    """
    if not isinstance(defaults, dict) or not isinstance(overrides, dict):
        return deepcopy(overrides)

    if "type" in defaults and "type" in overrides and defaults["type"] != overrides["type"]:
        return deepcopy(overrides)

    result = deepcopy(defaults)
    for key, value in overrides.items():
        default_value = defaults.get(key)
        result[key] = merge_config(default_value, value)
    return result


def _callback_key(item):
    """
        同名回调按阶段分别补齐默认配置，未指定阶段时用于训练
    """
    return item["type"], item.get("stage", "train")


def _with_default_callbacks(items):
    """
        自动补齐用户没有配置的默认回调
    """
    callbacks = []
    keys = set()
    for item in items:
        if isinstance(item, str):
            item = {"type": item}
        callbacks.append(item)
        keys.add(_callback_key(item))

    for item in ConfigManager.get_defaults("experiment", "callbacks"):
        if _callback_key(item) in keys:
            continue
        if item["type"] == "logger":
            callbacks.insert(0, item)
        else:
            callbacks.append(item)

    return callbacks


def _load_callbacks(items, directory, visualization):
    """
        整理普通回调，将旧版绘图回调合并到可视化配置中
    """
    result = []
    for item in items:
        callback = ConfigManager.component_config("callbacks", item)
        name = callback["type"]
        if name in ("curve", "feature_map", "visualization"):
            if name == "visualization":
                name = "detection"
            callback.pop("type")
            callback.setdefault("enabled", True)
            visualization[name] = merge_config(visualization[name], callback)
            continue

        if not callback.pop("enabled", True):
            continue

        for key in ("log_file", "save_dir"):
            if callback.get(key) is not None:
                callback[key] = str(directory / callback[key])

        if name == "logger" and "plot" in callback:
            visualization["curve"]["enabled"] = callback.pop("plot")
            visualization["curve"]["save_dir"] = str(Path(callback["log_file"]).parent / "curves")

        result.append(callback)
    return result


def _load_visualization(items, directory):
    """
        同一类数据可以配置多份绘图方式，未指定 source 时使用配置名
    """
    defaults = ConfigManager.get_defaults("experiment", "visualization")
    result = {}
    for name, item in items.items():
        source = item.get("source", name)
        if source not in defaults:
            raise ValueError(f"未知的可视化数据来源：{source}")
        config = merge_config(defaults[source], item)
        config["source"] = source
        if config["stage"] not in ("train", "eval"):
            raise ValueError(f"{name} 的 stage 必须为 train 或 eval")

        if source != "curve":
            stage_defaults = ConfigManager.get_defaults("visualization_stages", config["stage"])
            if config["mode"] == "all":
                config.setdefault("event", "on_batch_end")
            if config.get("event") == "on_batch_end":
                config.setdefault("fixed", False)
            config = merge_config(stage_defaults, config)
            if config["split"] == "val" and config["save_dir"] == defaults[source]["save_dir"]:
                config["save_dir"] = Path(config["save_dir"]) / "val"

        config["save_dir"] = str(directory / config["save_dir"])
        result[name] = config
    return result

"""
—————————————————————————————————————————— 读取传入的配置 ————————————————————————————————————————
"""

class ConfigManager:
    """
        统一读取实验配置和组件默认值，按需提供训练、评测和日志参数
    """

    def __init__(self, config_path, overrides = None):
        self.config_path = Path(config_path).resolve()
        self.config = self._load_config(overrides)

    def __getitem__(self, name):
        return self.config[name]

    def __setitem__(self, name, value):
        self.config[name] = value

    def get(self, name, default = None):
        return self.config.get(name, default)

    @property
    def device(self):
        return self.config["trainer"]["device"]

    @property
    def resume_path(self):
        return self.config["trainer"]["resume_path"]

    @property
    def checkpoint_path(self):
        return self.config["evaluator"]["checkpoint_path"]

    @property
    def fit_args(self):
        """
            只传递 fit 需要的参数，设备和断点路径由实验层处理
        """
        args = deepcopy(self.config["trainer"])
        args.pop("device")
        args.pop("resume_path")
        return args

    @property
    def eval_args(self):
        """
            每次评测前提取数据选择参数，权重路径由模型管理器使用
        """
        args = deepcopy(self.config["evaluator"])
        args.pop("checkpoint_path")
        return args

    @property
    def run_mode(self):
        mode = self.config["run_mode"]
        if mode not in ("train", "eval", "train_eval"):
            raise ValueError(f"不支持的 run_mode：{mode}，请选择 train、eval 或 train_eval")
        return mode

    @staticmethod
    def get_defaults(group, name=None):
        """
            用于获取默认配置
        """
        values = _DEFAULTS.get(group, {})
        if name is not None:
            values = values.get(name, {})
        return deepcopy(values)

    @classmethod
    def data_config(cls, config):
        """
            单独构建数据组件时只补齐缺少的参数，保留传入的变换和划分函数
        """
        result = cls.get_defaults("experiment", "data_manager")
        result.update(config)
        return result

    @classmethod
    def component_config(cls, group, config):
        """
            融合输入的配置和默认的配置
        """
        if isinstance(config, str):
            config = {"type": config}

        defaults = cls.get_defaults(group, config["type"])
        if group == "callbacks":
            for item in cls.get_defaults("experiment", "callbacks"):
                if _callback_key(item) == _callback_key(config):
                    defaults.update(item)
                    break
        return merge_config(defaults, config)

    @classmethod
    def get_run_config(cls, config):
        """
            补齐构建组件时才读取的默认参数，不改变模型构建过程
        """
        result = deepcopy(config)
        groups = {
            "optimizer": "optimizers",
            "scheduler": "schedulers",
            "loss": "losses"
        }

        for key, group in groups.items():
            if result.get(key) is not None:
                result[key] = cls.component_config(group, result[key])

        data_manager = result.get("data_manager") or {}
        splitter = data_manager.get("splitter")
        if isinstance(splitter, (dict, str)):
            data_manager["splitter"] = cls.component_config("splitters", splitter)

        for name, model in result.get("models", {}).items():
            model = cls.component_config("models", model)
            result["models"][name] = _expand_module_defaults(model)

        return result

    def _load_config(self, overrides):
        """
            合并实验默认值和用户配置，按配置文件所在目录解析回调和绘图路径
        """
        path = self.config_path
        experiment_defaults = self.get_defaults("experiment")
        visualization = experiment_defaults.pop("visualization")
        user_config = _read_yaml(path)
        if overrides:
            user_config = merge_config(user_config, overrides)
        config = merge_config(experiment_defaults, user_config)

        callbacks = list(user_config.get("callbacks") or [])
        # 旧的评测回调也合并到同一份配置中
        for item in config.pop("eval_callbacks", None) or []:
            if isinstance(item, str):
                item = {"type": item}
            item["stage"] = "eval"
            callbacks.append(item)
        callbacks = _with_default_callbacks(callbacks)
        config["callbacks"] = _load_callbacks(callbacks, path.parent, visualization)
        visualization = merge_config(visualization, config.get("visualization", {}))
        config["visualization"] = _load_visualization(visualization, path.parent)
        return config


# 保留已有的函数导入方式
get_defaults = ConfigManager.get_defaults
component_config = ConfigManager.component_config
get_run_config = ConfigManager.get_run_config


def load_config(config_path):
    """
        直接获取合并后的配置字典
    """
    return ConfigManager(config_path).config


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
            value = ConfigManager.component_config("modules", value)

        for key, item in value.items():
            value[key] = _expand_module_defaults(item)

    return value

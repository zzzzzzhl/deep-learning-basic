from copy import deepcopy
from pathlib import Path

import yaml


"""
—————————————————————————————————————————— 配置管理 ——————————————————————————————————————————
"""

class Config:
    """
        全局维护当前配置，实验和运行器共用加载时返回的字典
    """

    data = {}

    @classmethod
    def load(cls, config_path, overrides = None):
        """
            读取配置并合并临时参数，加载新实验时保留已有实验正在使用的配置
            临时参数中的顶层空字典表示清空对应配置段
        """
        with Path(config_path).open(encoding = "utf-8") as file:
            config = yaml.safe_load(file) or {}
        return cls.prepare(config, overrides)

    @classmethod
    def prepare(cls, config, overrides = None):
        """为本次实验合并临时参数并记录生效配置。"""
        for name, value in (overrides or {}).items():
            if value == {}:
                config[name] = {}
            else:
                config[name] = cls.merge_config(config.get(name), value)

        if config.get("run_mode") is None:
            config["run_mode"] = "train"

        cls.data = config
        return config

    @classmethod
    def get(cls, name, default = None):
        return cls.data.get(name, default)

    @staticmethod
    def copy_config(value):
        """
            递归复制配置中的字典和列表，模型、张量等对象沿用原引用
        """
        if isinstance(value, dict):
            result = {}
            for name, item in value.items():
                result[name] = Config.copy_config(item)
            return result

        if isinstance(value, list):
            result = []
            for item in value:
                result.append(Config.copy_config(item))
            return result

        return value

    @staticmethod
    def merge_config(defaults, overrides, *, recursive = True, deep = False):
        """
            用户配置覆盖默认值，列表和普通值直接替换

            @param recursive 是否递归合并同名的嵌套字典，关闭时只合并顶层字段
            @param deep 是否深拷贝合并结果，默认保留未合并对象的引用
        """
        result = overrides
        if isinstance(defaults, dict) and isinstance(overrides, dict):
            result = {**defaults, **overrides}
            if recursive:
                for name, default in defaults.items():
                    if name in overrides:
                        result[name] = Config.merge_config(default, overrides[name])

        return deepcopy(result) if deep else result

    @staticmethod
    def merge_configs(defaults, configs, *, recursive = True, deep = False):
        """
            为多个具名配置分别合并默认参数
        """
        result = {}
        for name, params in configs.items():
            result[name] = Config.merge_config(
                defaults, params, recursive = recursive, deep = deep
            )
        return result

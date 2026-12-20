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
        """
        with Path(config_path).open(encoding = "utf-8") as file:
            config = yaml.safe_load(file) or {}

        if overrides is not None:
            config = cls.merge_config(config, overrides)

        cls.data = config
        return config

    @classmethod
    def get(cls, name, default = None):
        return cls.data.get(name, default)

    @staticmethod
    def merge_config(defaults, overrides):
        """
            字典按字段递归合并，列表和普通值直接覆盖，不修改传入的配置
        """
        if not isinstance(defaults, dict) or not isinstance(overrides, dict):
            return deepcopy(overrides)

        result = deepcopy(defaults)
        for name, value in overrides.items():
            result[name] = Config.merge_config(defaults.get(name), value)
        return result

from abc import ABC, abstractmethod


class BaseTracker(ABC):
    """
        保存指标函数，统一各类任务的指标统计接口
    """

    def __init__(self, metrics):
        self.metrics = metrics

    @abstractmethod
    def reset(self):
        """清空上一轮的统计数据。"""
        pass

    @abstractmethod
    def update(self, *args, **kwargs):
        """累计一个批次的数据，具体参数由子类定义。"""
        pass

    @abstractmethod
    def compute(self):
        """汇总所有批次，返回指标名称和计算结果组成的字典。"""
        pass

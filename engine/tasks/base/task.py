from abc import ABC, abstractmethod
from torch import nn

class BaseTask(nn.Module, ABC):
    """
        基本的模型块，所有模型的基类，一个模型可以认为是一个工作
        @abstractmethod表示一个抽象类，需要继承实现了才能用
    """

    def __init__(self):
        super().__init__()

    @abstractmethod
    def forward(self, x):
        pass

    @abstractmethod
    def training_step(self, batch):
        pass

    @abstractmethod
    def validation_step(self, batch):
        pass

    def reset_metrics(self):
        """
            每轮验证开始前重置指标计数
        """
        pass

    def compute_metrics(self):
        """
            验证结束后计算各项指标，默认返回空字典
        """
        return {}

    def on_test_start(self):
        pass

    def test_step(self, batch):
        raise NotImplementedError

    def on_test_end(self):
        pass

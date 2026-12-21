from core import MODELS
from ..base import SequentialModel


@MODELS.register("simple_cnn")
class SimpleCNN(SequentialModel):
    """
        使用卷积主干和可选的输入层、输出头组装 SimpleCNN
    """

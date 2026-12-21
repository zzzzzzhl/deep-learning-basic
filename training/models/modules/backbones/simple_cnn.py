from core import MODULES
from ..blocks import SequentialBlock


@MODULES.register("SimpleCNNBackbone")
class SimpleCNNBackbone(SequentialBlock):
    """
        按配置顺序组装卷积主干，支持列表和按名称嵌套的网络块
    """

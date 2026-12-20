from core import MODULES
from ..blocks import SequentialBlock


@MODULES.register("Darknet")
class Darknet(SequentialBlock):
    """
        接收输入层输出的特征图，按配置顺序执行各个卷积块
    """

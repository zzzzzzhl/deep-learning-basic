from torchvision.ops import StochasticDepth

from core import MODULES


"""
—————————————————————————————————————————— 随机深度 ——————————————————————————————————————————
"""

@MODULES.register("DropPath")
class DropPath(StochasticDepth):
    """
        训练时按样本随机丢弃整个残差分支，评测时直接返回输入
        p：丢弃概率，同一样本的所有位置和通道共用一个掩码
    """

    def __init__(self, p):
        super().__init__(p = p, mode = "row")

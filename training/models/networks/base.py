from torch import nn

from core import MODELS
from ..modules.builder import build_layer


"""
—————————————————————————————————————————— 通用顺序模型 ——————————————————————————————————————————
"""

@MODELS.register("sequential_model")
class SequentialModel(nn.Module):
    """
        按输入层、主干网络、输出层的顺序执行，各部分可以传入配置或已有模块
        stem：可选的输入层，将原始输入转换成主干网络需要的特征
        backbone：主干网络
        head：可选的输出层，省略时直接返回主干网络的特征
    """

    def __init__(self, backbone, head = None, stem = None):
        super().__init__()
        self.stem = None
        self.head = None
        channels = None

        if stem is not None:
            self.stem, channels = build_layer(stem)

        self.backbone, channels = build_layer(backbone, channels)

        if head is not None:
            self.head, _ = build_layer(head, channels)

    def forward(self, x):
        if self.stem is not None:
            x = self.stem(x)

        x = self.backbone(x)

        if self.head is not None:
            x = self.head(x)
        return x

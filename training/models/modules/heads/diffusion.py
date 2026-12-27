from torch import nn
from core import MODULES
from ..builder import build_module


"""
—————————————————————————————————————————— 噪声预测头 ——————————————————————————————————————————
"""

@MODULES.register("NoisePredictionHead")
class NoisePredictionHead(nn.Module):
    """
        将 U-Net 输出的特征映射为与输入图片宽高相同的噪声预测

        @param in_channels 主干网络输出的特征通道数
        @param out_channels 带噪图片的通道数
        @param kernel_size 输出卷积的卷积核大小，自动填充以保持宽高
    """

    default_config = {
        "kernel_size": 3,
        "norm": {
            "type": "GroupNorm",
            "num_groups": 8
        },
        "activation": "SiLU"
    }

    def __init__(self, in_channels, out_channels, kernel_size, norm, activation):
        super().__init__()

        self.out_channels = out_channels
        self.conv = build_module(
            "ConvBlock",
            in_channels = in_channels,
            out_channels = out_channels,
            kernel_size = kernel_size,
            stride = 1,
            padding = "same",
            norm = norm,
            activation = activation,
            order = ["norm", "activation", "conv"]
        )

    def forward(self, x):
        return self.conv(x)

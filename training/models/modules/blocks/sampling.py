from core import MODULES
from models.modules.builder import build_module
from torch import nn

"""
—————————————————————————————————————————— 下采样 ——————————————————————————————————————————
"""

@MODULES.register("Downsample")
class Downsample(nn.Module):

    default_config = {
        "stride": 2,
        "activation": None
    }

    def __init__(self, in_channels, out_channels = None, **kwargs):
        super().__init__()

        if out_channels is None:
            out_channels = in_channels

        self.conv = build_module(
            "ConvBlock",
            in_channels = in_channels,
            out_channels = out_channels,
            **kwargs
        )

    def forward(self, x):
        return self.conv(x)

"""
—————————————————————————————————————————— 上采样 ——————————————————————————————————————————
"""

@MODULES.register("Upsample")
class Upsample(nn.Module):
    """
        通过插值扩大特征图的空间分辨率，再通过卷积提取特征

        @param scale_factor 放大倍数
        @param mode 插值方式
    """

    default_config = {
        "scale_factor": 2,
        "mode": "nearest",
        "activation": None
    }

    def __init__(self, in_channels, scale_factor, mode,
                 out_channels = None, **kwargs):
        super().__init__()

        if out_channels is None:
            out_channels = in_channels

        self.upsample = nn.Upsample(scale_factor = scale_factor, mode = mode)

        self.conv = build_module(
            "ConvBlock",
            in_channels = in_channels,
            out_channels = out_channels,
            **kwargs
        )

    def forward(self, x):
        x = self.upsample(x)
        x = self.conv(x)
        return x
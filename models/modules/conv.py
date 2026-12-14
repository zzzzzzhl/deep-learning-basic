from torch import nn
from core.register import MODULES

"""
    卷积模块
"""
@MODULES.register("ConvBlock")
class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1,
                 padding=1, batch_norm=False, pool=False, activation="ReLU"):
        super().__init__()

        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        ]

        if batch_norm:
            layers.append(nn.BatchNorm2d(out_channels))
        """
            根据传入的配置，激活函数也作为可配置选项
        """
        if activation is not None:
            if isinstance(activation, str):
                activation = {"type": activation}

            config = activation.copy()
            name = config.pop("type")

            layers.append(getattr(nn, name)(**config))
        if pool:
            layers.append(nn.MaxPool2d(2))

        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        for layer_idx, layer in enumerate(self.layers):
            x = layer(x)
        return x

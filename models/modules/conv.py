from torch import nn
from core import MODULES
from core.builder import build_activation, build_norm, build_pooling

"""
    卷积模块
"""
@MODULES.register("ConvBlock")
class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1,
                 padding=1, batch_norm=False, pool=False, activation="ReLU",
                 norm=None):
        super().__init__()

        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        ]

        if norm is None:
            norm = batch_norm
        if norm:
            layers.append(build_norm(norm, out_channels))

        if activation is not None:
            layers.append(build_activation(activation))

        if pool:
            layers.append(build_pooling(pool))

        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        for layer_idx, layer in enumerate(self.layers):
            x = layer(x)
        return x

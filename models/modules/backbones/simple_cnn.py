from torch import nn

from core import MODULES, builder


@MODULES.register("SimpleCNNBackbone")
class SimpleCNNBackbone(nn.Sequential):
    """按配置顺序执行各层，保留原来的数字层名。"""

    def __init__(self, layers, in_channels=None):
        modules, out_channels = builder.build_layers(layers, in_channels)
        super().__init__(*modules)
        self.out_channels = out_channels

    def forward(self, x):
        for block_idx, block in enumerate(self):
            x = block(x)
        return x

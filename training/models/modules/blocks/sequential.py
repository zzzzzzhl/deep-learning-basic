from torch import nn
from core import MODULES
from ..builder import build_layers


"""
—————————————————————————————————————————— 通用顺序块 ——————————————————————————————————————————
"""

@MODULES.register("SequentialBlock")
class SequentialBlock(nn.Sequential):
    """
        按配置顺序执行各层，内部可以继续嵌套 SequentialBlock
        layers：网络层列表或按层名组织的字典
        in_channels：第一层的输入通道数或特征维度
    """

    # 采集特征时继续查找内部的网络块
    is_feature_block = False

    def __init__(self, layers, in_channels = None):
        modules, out_channels = build_layers(layers, in_channels)
        super().__init__(*modules)
        self.out_channels = out_channels

        # 通过名称和下标都能访问同一层，权重只注册一次
        self.layer_indices = {}
        if isinstance(layers, dict):
            for index, name in enumerate(layers):
                self.layer_indices[name] = index

    def __getitem__(self, index):
        if isinstance(index, str):
            index = self.layer_indices[index]
        return super().__getitem__(index)

    def forward(self, x):
        for layer_idx, layer in enumerate(self):
            x = layer(x)
        return x

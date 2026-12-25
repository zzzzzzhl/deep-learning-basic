from collections import OrderedDict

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
        insert：原始下标到模块配置的映射，0 表示最前，层数表示末尾
    """

    # 采集特征时继续查找内部的网络块
    is_feature_block = False

    def __init__(self, layers, in_channels = None, insert = None):
        names = list(layers) if isinstance(layers, dict) else []
        original = list(layers.values()) if isinstance(layers, dict) else list(layers)
        additions = _insertions(insert, len(original))

        # 按执行顺序推算维度，原层仍用原始数字注册，保留权重和 Hook 路径。
        configs = {}
        indices = {}
        for index in range(len(original) + 1):
            if index in additions:
                key = f"insert_{index}"
                if key in names:
                    raise ValueError(f"插入模块与已有层重名：{key}")
                indices[key] = len(configs)
                configs[key] = additions[index]
            if index < len(original):
                if names:
                    indices[names[index]] = len(configs)
                configs[str(index)] = original[index]

        modules, out_channels = build_layers(configs, in_channels)
        super().__init__(OrderedDict(zip(configs, modules, strict = True)))
        self.out_channels = out_channels
        self.layer_indices = indices

    def __getitem__(self, index):
        if isinstance(index, str):
            index = self.layer_indices[index]
        return super().__getitem__(index)

    def forward(self, x):
        for layer_idx, layer in enumerate(self):
            x = layer(x)
        return x


def _insertions(insert, count):
    """接受 YAML 整数键和数字字符串，拒绝越界或重复的位置。"""
    if insert is None:
        return {}
    if not isinstance(insert, dict):
        raise TypeError("insert 需要提供下标到模块配置的字典")

    result = {}
    for index, config in insert.items():
        if isinstance(index, str) and index.isdecimal():
            index = int(index)
        if type(index) is not int or not 0 <= index <= count:
            raise ValueError(f"insert 下标 {index!r} 无效，请使用 0 到 {count} 的整数")
        if index in result:
            raise ValueError(f"insert 下标重复：{index}")
        result[index] = config
    return result

import torch
from torch import nn
from core import MODULES
from core.builder import merge_component_config
from models.modules.builder import build_layer, build_module


"""
—————————————————————————————————————————— 编码器下采样块 ——————————————————————————————————————————
"""

@MODULES.register("DownBlock")
class DownBlock(nn.Module):
    """
        下采样块

        @param depth 残差块数目
        @param block 残差块配置
        @param attention 注意力块配置
        @param downsample 下采样模块配置
        @param layers 按 block1、block2 等名称覆盖残差块，attention1 对应末尾的注意力块
    """

    default_config = {
        "depth": 2,
        "block": {"type": "ConditionalResBlock"},
        "attention": None,
        "downsample": {"type": "Downsample"},
        "layers": {}
    }

    def __init__(self, in_channels, out_channels, conditional_dim,
                 depth, block, attention, downsample, layers = None):
        super().__init__()

        self.blocks = _build_blocks(in_channels, out_channels, conditional_dim, depth, block, layers)

        # 构建注意力模块和下采样模块
        attention = _layer_config(attention, layers, "attention1")
        self.attention = build_module(attention, in_channels = out_channels)
        self.downsample = None
        self.out_channels = out_channels
        if downsample is not None:
            self.downsample, self.out_channels = build_layer(downsample, out_channels)

    def forward(self, x, condition):
        for block in self.blocks:
            x = block(x, condition)

        if self.attention is not None:
            x = self.attention(x)

        # 保留下采样前的特征
        skip = x

        if self.downsample is not None:
            x = self.downsample(x)

        return x, skip

"""
—————————————————————————————————————————— 中间特征块 ——————————————————————————————————————————
"""

@MODULES.register("MidBlock")
class MidBlock(nn.Module):
    """
        在保持特征图尺寸不变的情况下融合局部和全局特征

        @param depth 残差块数量
        @param block 残差块配置
        @param attention 注意力块配置
        @param layers 按名称覆盖单层，attention1 位于 block1 和 block2 之间
    """

    default_config = {
        "depth": 2,
        "block": {"type": "ConditionalResBlock"},
        "attention": {"type": "AttentionBlock"},
        "layers": {}
    }

    def __init__(self, in_channels, conditional_dim, depth, block, attention, layers = None):
        super().__init__()

        self.blocks = _build_blocks(in_channels, in_channels, conditional_dim, depth, block, layers)

        # 每两个残差块之间保留一个位置，关闭某层注意力时后面的编号不变
        self.attentions = nn.ModuleList()
        for index in range(1, depth):
            config = _layer_config(attention, layers, f"attention{index}")
            layer = build_module(config, in_channels = in_channels)
            self.attentions.append(layer)

    def forward(self, x, condition):
        for i, block in enumerate(self.blocks):
            x = block(x, condition)

            if i < len(self.attentions) and self.attentions[i] is not None:
                x = self.attentions[i](x)

        return x

"""
—————————————————————————————————————————— 解码器上采样块 ——————————————————————————————————————————
"""

@MODULES.register("UpBlock")
class UpBlock(nn.Module):
    """
        通过上采样恢复空间分辨率，融合编码器的跳跃连接特征

        @param skip_channels 跳跃连接特征的通道数
        @param depth 残差块数量
        @param block 残差块配置
        @param attention 注意力块配置
        @param upsample 上采样模块配置
        @param layers 按 block1、block2 等名称覆盖残差块，attention1 对应末尾的注意力块
    """

    default_config = {
        "depth": 2,
        "block": {"type": "ConditionalResBlock"},
        "attention": None,
        "upsample": {"type": "Upsample"},
        "layers": {}
    }

    def __init__(self, in_channels, out_channels, skip_channels,
                 conditional_dim, depth, block, attention, upsample, layers = None):
        super().__init__()

        # 构建上采样模块
        self.upsample = None
        if upsample is not None:
            self.upsample, in_channels = build_layer(upsample, in_channels)

        # 拼接跳跃连接后的通道数
        in_channels = in_channels + skip_channels

        self.blocks = _build_blocks(in_channels, out_channels, conditional_dim, depth, block, layers)

        # 构建注意力模块
        attention = _layer_config(attention, layers, "attention1")
        self.attention = build_module(attention, in_channels = out_channels)

    def forward(self, x, skip, condition):
        if self.upsample is not None:
            x = self.upsample(x)

            # 奇数尺寸下采样时向上取整，上采样后最多多出一行或一列
            height, width = skip.shape[-2:]
            if x.shape[-2] - height in (0, 1) and x.shape[-1] - width in (0, 1):
                x = x[:, :, :height, :width]

        # 沿通道维度拼接编码器特征
        x = torch.cat([x, skip], dim = 1)

        for block in self.blocks:
            x = block(x, condition)

        if self.attention is not None:
            x = self.attention(x)

        return x


"""
—————————————————————————————————————————— 内部构建方法 ——————————————————————————————————————————
"""

def _build_blocks(in_channels, out_channels, conditional_dim, depth, block, layers):
    """
        按顺序构建条件残差块，第一层对齐输入和输出通道
    """
    blocks = nn.ModuleList()
    for index in range(1, depth + 1):
        config = _layer_config(block, layers, f"block{index}")
        layer = build_module(
            config,
            in_channels = in_channels,
            out_channels = out_channels,
            conditional_dim = conditional_dim
        )
        blocks.append(layer)
        in_channels = out_channels

    return blocks


def _layer_config(config, layers, name):
    """
        在公共配置上合并指定层的参数，未指定的层沿用公共配置
    """
    if not layers or name not in layers:
        return config

    if isinstance(config, str):
        config = {"type": config}

    return merge_component_config(config, layers[name])

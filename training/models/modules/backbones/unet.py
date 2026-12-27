from torch import nn
from core import MODULES
from core.builder import merge_component_config
from models.modules.builder import build_module


"""
—————————————————————————————————————————— U-Net 主干网络 ——————————————————————————————————————————
"""

@MODULES.register("UNetBackbone")
class UNetBackbone(nn.Module):
    """
        编码器和解码器按分辨率配对，各阶段共用同一份条件向量

        @param channels 各阶段输出通道数
        @param conditional_dim 条件向量维度
        @param down_block 编码器模块配置
        @param mid_block 中间模块配置
        @param up_block 解码器模块配置
        @param layers 按 stage1、stage2 等名称覆盖对应阶段的 down_block 和 up_block
    """

    default_config = {
        "channels": [64, 128],
        "down_block": {"type": "DownBlock"},
        "mid_block": {"type": "MidBlock"},
        "up_block": {"type": "UpBlock"},
        "layers": {}
    }

    def __init__(self, in_channels, channels, conditional_dim,
                 down_block, mid_block, up_block, layers):
        super().__init__()

        self.down_blocks = nn.ModuleList()
        defaults = {"down_block": down_block, "up_block": up_block}
        decoder = []

        # 构建编码器，保留对应的解码器配置和跳跃连接通道数
        for index, out_channels in enumerate(channels, start = 1):
            stage = merge_component_config(defaults, layers.get(f"stage{index}", {}))
            layer = build_module(
                stage["down_block"],
                in_channels = in_channels,
                out_channels = out_channels,
                conditional_dim = conditional_dim
            )

            self.down_blocks.append(layer)
            decoder.append((stage["up_block"], out_channels))
            in_channels = getattr(layer, "out_channels", out_channels)

        # 中间块保持通道数和空间尺寸不变
        self.mid_block = build_module(
            mid_block,
            in_channels = in_channels,
            conditional_dim = conditional_dim
        )

        # 从最深层开始，逐级恢复到对应编码器的通道数
        self.up_blocks = nn.ModuleList()
        for config, out_channels in reversed(decoder):
            layer = build_module(
                config,
                in_channels = in_channels,
                out_channels = out_channels,
                skip_channels = out_channels,
                conditional_dim = conditional_dim
            )

            self.up_blocks.append(layer)
            in_channels = out_channels

        self.out_channels = in_channels

    def forward(self, x, condition):
        skips = []
        for block in self.down_blocks:
            x, skip = block(x, condition)
            skips.append(skip)

        x = self.mid_block(x, condition)

        # 最后保存的特征对应第一个上采样块
        for block in self.up_blocks:
            skip = skips.pop()
            x = block(x, skip, condition)

        return x

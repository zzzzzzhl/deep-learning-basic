from core import Config, MODULES
from core.builder import merge_component_config, split_param
from ..blocks import SequentialBlock


"""
—————————————————————————————————————————— 残差主干网络 ——————————————————————————————————————————
"""

@MODULES.register("ResNetBackbone")
class ResNetBackbone(SequentialBlock):
    """
        接收输入层输出的特征图，依次执行各个残差阶段
        in_channels：第一个残差块的输入通道数
        block：残差块配置
        channels：各阶段的输出通道数
        repeats：各阶段的残差块数量
        strides：各阶段第一个残差块的步长
        layers：按 stage1、block1 等名称覆盖预设
        insert：按原始阶段下标插入模块，阶段内部可在 layers.stageN.insert 中配置
    """

    default_config = {
        "layers": {}
    }

    def __init__(self, in_channels, block, channels, strides, layers, repeats, insert = None):
        if isinstance(block, str):
            block = {"type": block}
        _, block = split_param(block, "in_channels")

        stages = {}
        settings = zip(channels, repeats, strides, strict = True)
        for stage_idx, (out_channels, count, stride) in enumerate(settings, start = 1):
            blocks = {}

            # 每个阶段只有第一个残差块使用配置中的步长
            for block_idx in range(1, count + 1):
                blocks[f"block{block_idx}"] = Config.merge_config(block, {
                    "out_channels": out_channels,
                    "stride": stride if block_idx == 1 else 1
                })

            stages[f"stage{stage_idx}"] = {
                "type": "SequentialBlock",
                "layers": blocks
            }

        stages = merge_component_config(stages, layers)
        super().__init__(stages, in_channels, insert = insert)

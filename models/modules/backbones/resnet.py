from torch import nn

from core import MODULES, builder


@MODULES.register("ResNetBackbone")
class ResNetBackbone(nn.Module):
    """提取残差网络最后一个阶段的特征图。"""

    def __init__(self, stem, backbone):
        super().__init__()
        self.stem = builder.build_module(stem)
        self.backbone, self.out_channels = self._make_backbone(
            stem["out_channels"], **backbone
        )

    def _make_backbone(self, in_channels, block, channels, layers, strides):
        if isinstance(block, str):
            block = {"type": block}
        else:
            block = block.copy()
            block.pop("in_channels", None)

        stages = nn.ModuleList()
        current_channels = in_channels

        for out_channels, count, stride in zip(
            channels, layers, strides, strict=True
        ):
            stage_configs = []

            for i in range(count):
                block_config = block.copy()
                block_config["out_channels"] = out_channels
                block_config["stride"] = stride if i == 0 else 1
                stage_configs.append(block_config)

            stage, current_channels = builder.build_layers(stage_configs, current_channels)
            stages.append(stage)

        return stages, current_channels

    def forward(self, x):
        x = self.stem(x)

        for stage_idx, stage in enumerate(self.backbone):
            for block_idx, block in enumerate(stage):
                x = block(x)

        return x

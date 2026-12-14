from torch import nn
from core import MODELS, builder

"""
    resnet模型
    输入层，中间层，输出层
"""
@MODELS.register("resnet")
class ResNet(nn.Module):
    def __init__(self, stem, backbone, head):
        super().__init__()

        self.stem = builder.build_module(stem)
        self.backbone = self._make_backbone(backbone, stem["out_channels"])
        self.head = builder.build_module(head)

    def _make_backbone(self, config, in_channels):
        block = config["block"]
        channels = config["channels"]
        layers = config["layers"]
        strides = config["strides"]

        stages = nn.ModuleList()

        for out_channels, count, stride in zip(
            channels, layers, strides, strict=True
        ):
            stage = nn.ModuleList()

            for i in range(count):
                block_config = block.copy()

                block_config.update({
                    "in_channels": in_channels,
                    "out_channels": out_channels,
                    "stride": stride if i == 0 else 1
                })

                layer = builder.build_module(block_config)
                stage.append(layer)

                in_channels = out_channels

            stages.append(stage)

        return stages

    def forward(self, x):
        x = self.stem(x)

        for stage_idx, stage in enumerate(self.backbone):
            for block_idx, block in enumerate(stage):
                x = block(x)

        x = self.head(x)

        return x

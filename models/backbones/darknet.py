from torch import nn
from core import MODULES, builder

@MODULES.register("Darknet")
class Darknet(nn.Module):
    """
        yolov1的主干网络
    """

    def __init__(self, stem, backbone):
        super().__init__()

        self.stem = builder.build_module(stem)

        self.backbone, self.out_channels = builder.build_layers(
            backbone, in_channels=stem["out_channels"]
        )

    def forward(self, x):
        x = self.stem(x)

        for layer_idx, layer in enumerate(self.backbone):
            x = layer(x)

        return x

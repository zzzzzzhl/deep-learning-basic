from torch import nn

from core import MODELS, builder


@MODELS.register("yolov1")
class YOLOv1(nn.Module):
    def __init__(self, backbone, head):
        super().__init__()

        self.backbone = builder.build_module(backbone)

        self.head = builder.build_module(
            head,
            in_channels = self.backbone.out_channels
        )

    def forward(self, x):
        x = self.backbone(x)
        x = self.head(x)
        return x

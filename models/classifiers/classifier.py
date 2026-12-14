from torch import nn

from core import MODELS, builder
from ..backbones import ResNetBackbone


@MODELS.register("classifier")
class Classifier(nn.Module):
    """通过配置组合主干网络和分类头。"""

    def __init__(self, backbone, head):
        super().__init__()
        self.backbone = builder.build_module(backbone)
        self.head = builder.build_module(head)

    def forward(self, x):
        x = self.backbone(x)
        x = self.head(x)
        return x


@MODELS.register("simple_cnn")
class SimpleCNN(Classifier):
    """兼容已有的列表式 backbone 配置。"""

    def __init__(self, backbone, head, in_channels=None):
        super().__init__(
            backbone={
                "type": "SimpleCNNBackbone",
                "layers": backbone,
                "in_channels": in_channels,
            },
            head=head,
        )


@MODELS.register("resnet")
class ResNet(ResNetBackbone):
    """保留已有权重的 stem、backbone 和 head 三组键名。"""

    def __init__(self, stem, backbone, head):
        super().__init__(stem, backbone)
        self.head = builder.build_module(head)

    def forward(self, x):
        x = super().forward(x)
        x = self.head(x)
        return x

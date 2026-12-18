from torch import nn

from core import MODELS, builder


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

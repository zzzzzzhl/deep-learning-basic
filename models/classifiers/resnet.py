from core import MODELS, builder
from ..modules import ResNetBackbone


@MODELS.register("resnet")
class ResNet(ResNetBackbone):
    """
        在残差主干后接入分类头，保留 stem、backbone 和 head 三组权重名称
    """

    def __init__(self, stem, backbone, head):
        super().__init__(stem, backbone)
        self.head = builder.build_module(head)

    def forward(self, x):
        x = super().forward(x)
        x = self.head(x)
        return x

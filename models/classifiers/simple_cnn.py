from core import MODELS
from .classifier import Classifier


@MODELS.register("simple_cnn")
class SimpleCNN(Classifier):
    """
        使用配置中的网络层构建 SimpleCNN 主干，再接入分类头
    """

    def __init__(self, backbone, head, in_channels = None):
        super().__init__(
            backbone = {
                "type": "SimpleCNNBackbone",
                "layers": backbone,
                "in_channels": in_channels
            },
            head = head
        )

from torch import nn
from core import MODULES, get_defaults
from core.builder import build_pooling

_defaults = get_defaults("modules", "ClassificationHead")

@MODULES.register("ClassificationHead")
class ClassificationHead(nn.Module):
    """
        分类任务的适配头
        输入通道，
        输出类别数，
        池化适配，
        随机丢弃
    """

    def __init__(self, in_features, num_classes,
                 pool=_defaults["pool"], dropout=_defaults["dropout"]):
        super().__init__()

        layers = []

        if pool:
            layers.append(build_pooling(pool))

        layers.append(nn.Flatten())

        if dropout > 0:
            layers.append(nn.Dropout(dropout))

        layers.append(nn.Linear(in_features, num_classes))

        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        for layer_idx, layer in enumerate(self.layers):
            x = layer(x)
        return x

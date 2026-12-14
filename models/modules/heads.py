from torch import nn
from core.register import MODULES

"""
    分类任务的适配头
    输入通道，
    输出类别数，
    池化适配，
    随机丢弃
"""
@MODULES.register("ClassificationHead")
class ClassificationHead(nn.Module):
    def __init__(self, in_features, num_classes,
                 pool=None, dropout=0):
        super().__init__()

        layers = []

        if pool is not None:
            config = pool.copy()
            name = config.pop("type")
            layers.append(getattr(nn, name)(**config))

        layers.append(nn.Flatten())

        if dropout > 0:
            layers.append(nn.Dropout(dropout))

        layers.append(nn.Linear(in_features, num_classes))

        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        for layer_idx, layer in enumerate(self.layers):
            x = layer(x)
        return x

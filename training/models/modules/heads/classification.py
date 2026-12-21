from torch import nn
from core import MODULES
from core.builder import build_pooling


@MODULES.register("ClassificationHead")
class ClassificationHead(nn.Module):
    """
        in_features：线性层的输入维度
        num_classes：分类数量
        pool：auto 按输入形状决定是否池化，None 直接展平，也可以指定池化层
        dropout：随机丢弃率
    """

    default_config = {
        "pool": "auto",
        "dropout": 0
    }

    def __init__(self, in_features, num_classes, pool, dropout):
        super().__init__()

        self.in_features = in_features
        self.auto_pool = pool == "auto"

        layers = []
        if pool and not self.auto_pool:
            layers.append(build_pooling(pool))

        layers.append(nn.Flatten())

        if dropout > 0:
            layers.append(nn.Dropout(dropout))

        layers.append(nn.Linear(in_features, num_classes))

        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        # 按通道分类时取每个通道的空间平均值，向量和指定展平维度的输入保持原样
        if self.auto_pool and x.ndim == 4 and x.size(1) == self.in_features:
            x = x.mean(dim = (2, 3))

        for layer_idx, layer in enumerate(self.layers):
            x = layer(x)
        return x

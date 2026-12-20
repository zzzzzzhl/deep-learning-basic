"""集中定义模型的目标检测头。"""

from torch import nn
from core import MODULES
from core.builder import build_activation, build_pooling


@MODULES.register("YOLOv1Head")
class YOLOv1Head(nn.Module):
    """
        yolov1的检测头
    """

    default_config = {
        "feature_size": 7,
        "grid_size": 7,
        "boxes_per_cell": 2,
        "hidden_dim": 4096,
        "dropout": 0.5,
        "activation": {
            "type": "LeakyReLU",
            "negative_slope": 0.1
        },
        "pool": None
    }

    def __init__(self, in_channels, num_classes, feature_size, grid_size,
                 boxes_per_cell, hidden_dim, dropout, activation, pool):
        super().__init__()

        self.feature_size = feature_size
        self.grid_size = grid_size
        self.num_classes = num_classes
        self.output_dim = boxes_per_cell * 5 + num_classes

        self.pool = build_pooling(pool)

        self.flatten = nn.Flatten()

        self.fc1 = nn.Linear(in_channels * feature_size * feature_size, hidden_dim)
        self.activation = build_activation(activation)
        self.dropout = nn.Dropout(dropout)

        self.fc2 = nn.Linear(hidden_dim, grid_size * grid_size * self.output_dim)

    def forward(self, x):
        x = self.pool(x)

        # 池化后的尺寸可能不同的
        if x.shape[-2:] != (self.feature_size, self.feature_size):
            raise ValueError("输入特征图尺寸不匹配")

        x = self.flatten(x)
        x = self.fc1(x)
        x = self.activation(x)
        x = self.dropout(x)

        x = self.fc2(x)

        x = x.reshape(x.size(0), self.grid_size, self.grid_size, self.output_dim)

        return x

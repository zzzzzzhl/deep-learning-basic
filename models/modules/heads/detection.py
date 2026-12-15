"""集中定义模型的目标检测头。"""

from torch import nn
from core import MODULES, get_defaults
from core.builder import build_activation, build_pooling


_defaults = get_defaults("modules", "YOLOv1Head")
@MODULES.register("YOLOv1Head")
class YOLOv1Head(nn.Module):
    """
        yolov1的检测头
    """

    def __init__(self, in_channels, num_classes,
                    feature_size = _defaults["feature_size"],
                    grid_size=_defaults["grid_size"],
                    boxes_per_cell=_defaults["boxes_per_cell"],
                    hidden_dim=_defaults["hidden_dim"],
                    dropout=_defaults["dropout"],
                    activation=_defaults["activation"],
                    pool=_defaults["pool"]):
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

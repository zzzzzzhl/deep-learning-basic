from torch import nn
from core.register import MODELS, MODULES
from core.builder import build_from_config

import models.modules.conv
import models.modules.heads

"""
    简单模型，可用于训练mnist数据集
"""
@MODELS.register("simple_cnn")
class SimpleCNN(nn.Module):
    def __init__(self, backbone, head):
        super().__init__()

        self.backbone = nn.Sequential()

        for config in backbone:
            module = build_from_config(config, MODULES)
            self.backbone.append(module)

        self.head = build_from_config(head, MODULES)

    def forward(self, x):
        for block_idx, block in enumerate(self.backbone):
            x = block(x)

        x = self.head(x)
        return x

from torch import nn

from core import MODELS, builder

"""
    简单模型，可用于训练mnist数据集
"""
@MODELS.register("simple_cnn")
class SimpleCNN(nn.Module):
    def __init__(self, backbone, head):
        super().__init__()

        self.backbone = nn.Sequential()

        for config in backbone:
            module = builder.build_module(config)
            self.backbone.append(module)

        self.head = builder.build_module(head)

    def forward(self, x):
        for block_idx, block in enumerate(self.backbone):
            x = block(x)

        x = self.head(x)
        return x

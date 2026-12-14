from torch import nn
from core import MODULES, get_defaults
from core.builder import build_activation
from .conv import ConvBlock

_defaults = get_defaults("modules", "BasicBlock")


@MODULES.register("BasicBlock")
class BasicBlock(nn.Module):
    """activation 控制第一层卷积后的激活，out_activation 控制残差相加后的激活。"""

    def __init__(self, in_channels, out_channels, stride=_defaults["stride"],
                 activation=_defaults["activation"],
                 out_activation=_defaults["out_activation"], norm=_defaults["norm"]):
        super().__init__()

        # 主分支
        self.conv1 = ConvBlock(
            in_channels, out_channels, stride=stride,
            norm=norm, activation=activation
        )
        self.conv2 = ConvBlock(
            out_channels, out_channels, norm=norm, activation=None
        )

        # 残差分支
        self.shortcut = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = ConvBlock(
                in_channels, out_channels, kernel_size=1, stride=stride,
                padding=0, norm=norm, activation=None
            )

        self.out_activation = build_activation(out_activation)

    def forward(self, x):
        identity = self.shortcut(x)

        x = self.conv1(x)
        x = self.conv2(x)

        x = x + identity
        x = self.out_activation(x)

        return x

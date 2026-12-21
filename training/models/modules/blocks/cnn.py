from torch import nn
from core import MODULES
from core.builder import build_activation, build_module, build_norm, build_pooling


"""
—————————————————————————————————————————— 卷积块 ——————————————————————————————————————————
"""

@MODULES.register("ConvBlock")
class ConvBlock(nn.Module):
    """
        按顺序组合卷积、归一化、激活函数和池化
        in_channels：输入通道数
        out_channels：输出通道数
        kernel_size：卷积核大小
        stride：卷积步长
        padding：输入特征图的填充大小
        norm：归一化层的名称或配置
        activation：激活函数的名称或配置，None 表示不使用激活函数
        pool：池化层配置，True 表示使用 2 × 2 的最大池化
    """

    default_config = {
        "kernel_size": 3,
        "stride": 1,
        "padding": 1,
        "norm": None,
        "activation": "ReLU",
        "pool": False
    }

    def __init__(self, in_channels, out_channels, kernel_size, stride, padding,
                 pool, activation, norm):
        super().__init__()

        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        ]

        if norm:
            layers.append(build_norm(norm, out_channels))

        if activation is not None:
            layers.append(build_activation(activation))

        if pool:
            layers.append(build_pooling(pool))

        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        for layer_idx, layer in enumerate(self.layers):
            x = layer(x)
        return x


"""
—————————————————————————————————————————— 常用卷积组合 ——————————————————————————————————————————
"""

@MODULES.register("ConvReLU")
def conv_relu(in_channels, out_channels, **kwargs):
    """
        组合卷积和 ReLU 激活函数
        in_channels：输入通道数
        out_channels：输出通道数
        kwargs：其余参数传给 ConvBlock，指定 activation 时使用传入的激活函数
    """
    kwargs.setdefault("activation", "ReLU")

    return build_module(
        "ConvBlock",
        in_channels = in_channels,
        out_channels = out_channels,
        **kwargs
    )


@MODULES.register("ConvGELU")
def conv_gelu(in_channels, out_channels, **kwargs):
    """
        组合卷积和 GELU 激活函数
        in_channels：输入通道数
        out_channels：输出通道数
        kwargs：其余参数传给 ConvBlock，指定 activation 时使用传入的激活函数
    """
    kwargs.setdefault("activation", "GELU")

    return build_module(
        "ConvBlock",
        in_channels = in_channels,
        out_channels = out_channels,
        **kwargs
    )


"""
—————————————————————————————————————————— 残差块 ——————————————————————————————————————————
"""

@MODULES.register("BasicBlock")
class BasicBlock(nn.Module):
    """
        由两层 3 × 3 卷积组成的残差块，用于 ResNet18 和 ResNet34
        activation：第一层卷积后的激活函数
        out_activation：主分支和残差分支相加后的激活函数
    """

    default_config = {
        "stride": 1,
        "norm": "BatchNorm2d",
        "activation": "ReLU",
        "out_activation": "ReLU"
    }

    def __init__(self, in_channels, out_channels, stride, activation, out_activation, norm):
        super().__init__()

        # 主分支
        self.conv1 = build_module(
            "ConvBlock", in_channels = in_channels, out_channels = out_channels,
            stride = stride, norm = norm, activation = activation
        )
        self.conv2 = build_module(
            "ConvBlock", in_channels = out_channels, out_channels = out_channels,
            norm = norm, activation = None
        )

        # 残差分支
        self.shortcut = _build_shortcut(in_channels, out_channels, stride, norm)

        self.out_activation = build_activation(out_activation)

    def forward(self, x):
        identity = self.shortcut(x)

        x = self.conv1(x)
        x = self.conv2(x)

        x = x + identity
        x = self.out_activation(x)

        return x


@MODULES.register("Bottleneck")
class Bottleneck(nn.Module):
    """
        由三层卷积组成的瓶颈残差块，用于 ResNet50、ResNet101 和 ResNet152
        in_channels：输入通道数
        out_channels：最后一层卷积的输出通道数
        expansion：输出通道数与中间通道数的比值
        stride：中间卷积的步长
        activation：前两层卷积后的激活函数
        out_activation：主分支和残差分支相加后的激活函数
        norm：归一化层的名称或配置
    """

    # 按块采集特征时，将整个瓶颈残差块作为一层
    is_feature_block = True

    default_config = {
        "expansion": 4,
        "stride": 1,
        "norm": "BatchNorm2d",
        "activation": "ReLU",
        "out_activation": "ReLU"
    }

    def __init__(self, in_channels, out_channels, expansion, stride,
                 activation, out_activation, norm):
        super().__init__()

        if type(expansion) is not int or expansion <= 0 or out_channels % expansion != 0:
            raise ValueError("expansion 必须为正整数，且能整除 out_channels")
        hidden_channels = out_channels // expansion

        # 先用 1 × 1 卷积调整通道数，再用 3 × 3 卷积提取空间特征
        self.conv1 = build_module(
            "ConvBlock", in_channels = in_channels, out_channels = hidden_channels,
            kernel_size = 1, padding = 0, norm = norm, activation = activation
        )
        self.conv2 = build_module(
            "ConvBlock", in_channels = hidden_channels, out_channels = hidden_channels,
            stride = stride, norm = norm, activation = activation
        )

        # 将通道数扩展到当前阶段的输出通道数
        self.conv3 = build_module(
            "ConvBlock", in_channels = hidden_channels, out_channels = out_channels,
            kernel_size = 1, padding = 0, norm = norm, activation = None
        )

        # 残差分支
        self.shortcut = _build_shortcut(in_channels, out_channels, stride, norm)

        self.out_activation = build_activation(out_activation)

    def forward(self, x):
        identity = self.shortcut(x)

        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)

        x = x + identity
        x = self.out_activation(x)

        return x


"""
—————————————————————————————————————————— 残差分支对齐 ——————————————————————————————————————————
"""

def _build_shortcut(in_channels, out_channels, stride, norm):
    """
        输入输出尺寸相同时直接保留输入，否则使用 1 × 1 卷积对齐通道数和宽高
    """
    if stride == 1 and in_channels == out_channels:
        return nn.Identity()

    return build_module(
        "ConvBlock", in_channels = in_channels, out_channels = out_channels,
        kernel_size = 1, stride = stride, padding = 0, norm = norm, activation = None
    )

from torch import nn
from core import MODULES
from ..builder import build_activation, build_module


"""
—————————————————————————————————————————— 基础残差块 ——————————————————————————————————————————
"""

@MODULES.register("BasicBlock")
class BasicBlock(nn.Module):
    """
        由两层 3 × 3 卷积组成的残差块，用于 ResNet18 和 ResNet34

        @param activation 第一层卷积后的激活函数
        @param out_activation 主分支与跳跃分支相加后的激活函数
    """

    default_config = {
        "stride": 1,
        "norm": "BatchNorm2d",
        "activation": "ReLU",
        "out_activation": "ReLU"
    }

    def __init__(self, in_channels, out_channels, stride, activation, out_activation, norm):
        super().__init__()

        # 主分支使用两层 3 × 3 卷积，第一层控制步长
        self.conv1 = build_module(
            "ConvBlock", in_channels = in_channels, out_channels = out_channels,
            stride = stride, norm = norm, activation = activation
        )
        self.conv2 = build_module(
            "ConvBlock", in_channels = out_channels, out_channels = out_channels,
            norm = norm, activation = None
        )

        # 跳跃分支
        self.shortcut = _build_shortcut(in_channels, out_channels, stride, norm)

        self.out_activation = build_activation(out_activation)

    def forward(self, x):
        identity = self.shortcut(x)

        x = self.conv1(x)
        x = self.conv2(x)

        x = x + identity
        x = self.out_activation(x)

        return x


"""
—————————————————————————————————————————— 瓶颈残差块 ——————————————————————————————————————————
"""

@MODULES.register("Bottleneck")
class Bottleneck(nn.Module):
    """
        由三层卷积组成的瓶颈残差块，用于 ResNet50、ResNet101 和 ResNet152

        @param in_channels 输入通道数
        @param out_channels 最后一层卷积的输出通道数
        @param expansion 输出通道数与中间通道数的比值
        @param stride 中间卷积的步长
        @param activation 前两层卷积后的激活函数
        @param out_activation 主分支与跳跃分支相加后的激活函数
        @param norm 归一化层的名称或配置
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

        # 跳跃分支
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
—————————————————————————————————————————— 条件残差块 ——————————————————————————————————————————
"""

@MODULES.register("ConditionalResBlock")
class ConditionalResBlock(nn.Module):
    """
        将条件向量映射到特征图的通道维度，融合后进行残差计算

        @param in_channels 输入通道数
        @param out_channels 输出通道数
        @param conditional_dim 条件向量维度
    """

    default_config = {
        "norm": {
            "type": "GroupNorm",
            "num_groups": 8
        },
        "activation": "SiLU",
        "dropout": 0.0
    }

    def __init__(self, in_channels, out_channels, conditional_dim, norm, activation, dropout):
        super().__init__()

        self.conv1 = build_module(
            "ConvBlock", in_channels = in_channels, out_channels = out_channels,
            norm = norm, activation = activation, order = ["norm", "activation", "conv"]
        )

        # 将条件向量映射到第一层卷积的输出通道数
        self.condition_activation = build_activation(activation)
        self.condition_projection = nn.Linear(conditional_dim, out_channels)

        self.conv2 = build_module(
            "ConvBlock", in_channels = out_channels, out_channels = out_channels,
            norm = norm, activation = activation, dropout = dropout,
            order = ["norm", "activation", "dropout", "conv"]
        )

        self.shortcut = _build_shortcut(in_channels, out_channels, stride = 1, norm = None)

    def forward(self, x, condition):
        identity = self.shortcut(x)
        x = self.conv1(x)
        condition = self.condition_activation(condition)
        condition = self.condition_projection(condition)

        # 融合条件特征
        x = x + condition[:, :, None, None]

        # 第二层卷积
        x = self.conv2(x)

        # 残差连接
        return x + identity

"""
—————————————————————————————————————————— 跳跃连接 ——————————————————————————————————————————
"""

def _build_shortcut(in_channels, out_channels, stride, norm):
    """
        步长为 1 且通道数不变时使用恒等映射，否则用 1 × 1 卷积对齐通道数和空间尺寸
    """
    if stride == 1 and in_channels == out_channels:
        return nn.Identity()

    return build_module(
        "ConvBlock", in_channels = in_channels, out_channels = out_channels,
        kernel_size = 1, stride = stride, padding = 0, norm = norm, activation = None
    )

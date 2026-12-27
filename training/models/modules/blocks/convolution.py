from torch import nn
from core import MODULES
from ..builder import build_activation, build_module, build_norm, build_pooling


"""
—————————————————————————————————————————— 基础卷积块 ——————————————————————————————————————————
"""

@MODULES.register("ConvBlock")
class ConvBlock(nn.Module):
    """
        按 order 指定的顺序组合卷积、归一化、激活、Dropout 和池化

        @param in_channels 输入通道数
        @param out_channels 输出通道数
        @param kernel_size 卷积核大小
        @param stride 卷积步长
        @param padding 输入特征图的填充大小
        @param order 执行顺序，必须包含一次 conv，省略的操作不参与构建
        @param norm 归一化层的名称或配置
        @param activation 激活函数的名称或配置，None 表示不使用激活函数
        @param dropout 训练时随机丢弃元素的概率，设为 0 时不创建 Dropout 层
        @param pool 池化层配置，True 表示使用 2 × 2 的最大池化
    """

    default_config = {
        "kernel_size": 3,
        "stride": 1,
        "padding": 1,
        "norm": None,
        "activation": "ReLU",
        "dropout": 0.0,
        "pool": False,
        "order": ("conv", "norm", "activation", "dropout", "pool")
    }

    def __init__(self, in_channels, out_channels, kernel_size, stride, padding,
                 pool, activation, norm, order = default_config["order"],
                 dropout = default_config["dropout"]):
        super().__init__()

        if order.count("conv") != 1:
            raise ValueError("ConvBlock 的 order 必须包含一次 conv")

        layers = []
        channels = in_channels

        for name in order:
            if name == "conv":
                layers.append(nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding))
                channels = out_channels

            elif name == "norm":
                # 卷积前使用输入通道数，卷积后使用输出通道数
                if norm:
                    layers.append(build_norm(norm, channels))

            elif name == "activation":
                if activation is not None:
                    layers.append(build_activation(activation))

            elif name == "dropout":
                if dropout:
                    layers.append(nn.Dropout(dropout))

            elif name == "pool":
                if pool:
                    layers.append(build_pooling(pool))

            else:
                raise ValueError(f"ConvBlock 不支持的操作：{name}")

        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        for layer_idx, layer in enumerate(self.layers):
            x = layer(x)
        return x


"""
—————————————————————————————————————————— 卷积与 ReLU 激活 ——————————————————————————————————————————
"""

@MODULES.register("ConvReLU")
def conv_relu(in_channels, out_channels, **kwargs):
    """
        默认使用 ReLU，可通过 activation 覆盖，其他参数传给 ConvBlock
    """
    kwargs.setdefault("activation", "ReLU")

    return build_module(
        "ConvBlock",
        in_channels = in_channels,
        out_channels = out_channels,
        **kwargs
    )


"""
—————————————————————————————————————————— 卷积与 GELU 激活 ——————————————————————————————————————————
"""

@MODULES.register("ConvGELU")
def conv_gelu(in_channels, out_channels, **kwargs):
    """
        默认使用 GELU，可通过 activation 覆盖，其他参数传给 ConvBlock
    """
    kwargs.setdefault("activation", "GELU")

    return build_module(
        "ConvBlock",
        in_channels = in_channels,
        out_channels = out_channels,
        **kwargs
    )

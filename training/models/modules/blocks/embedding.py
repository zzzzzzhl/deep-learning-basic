import torch
from torch import nn
import math
from core import MODULES
from ..builder import build_module


"""
—————————————————————————————————————————— 图像分块嵌入 ——————————————————————————————————————————
"""

@MODULES.register("PatchEmbedding")
class PatchEmbedding(nn.Module):
    """
        将图片化成网格，每个网格作为一个模块，比如14 * 14，总共196个patch，这196个patch就是变成词嵌入的一个类似token，卷积核的数量就是用多少维度去表示这个token
        通过这个卷积后转化为对应的格式
    """
    def __init__(self, in_channels, embed_dim, patch_size):
        super().__init__()

        self.projection = nn.Conv2d(in_channels = in_channels, out_channels = embed_dim, kernel_size = patch_size, stride = patch_size)

    def forward(self, x):
        x = self.projection(x)
        x = x.flatten(2)
        x = x.transpose(1, 2)

        return x


"""
—————————————————————————————————————————— 卷积图像嵌入 ——————————————————————————————————————————
"""

@MODULES.register("ConvPatchEmbedding")
class ConvPatchEmbedding(nn.Module):
    """
        每层用步长为 2 的重叠卷积提取局部特征，最后将每个位置映射为一个 Token
        channels：每层的输出通道数，层数决定总下采样倍数
        patch_size：总下采样倍数，与 ViTStem 计算位置编码时使用的步长一致
    """

    default_config = {
        "channels": [32, 64, 128, 128],
        "norm": "BatchNorm2d",
        "activation": "GELU"
    }

    def __init__(self, in_channels, embed_dim, patch_size, channels, norm, activation):
        super().__init__()

        if 2 ** len(channels) != patch_size:
            raise ValueError("卷积嵌入的下采样倍数 2 ** len(channels) 必须等于 patch_size")

        self.layers = nn.ModuleList()
        for out_channels in channels:
            layer = build_module(
                "ConvBlock",
                in_channels = in_channels,
                out_channels = out_channels,
                kernel_size = 3,
                stride = 2,
                padding = 1,
                norm = norm,
                activation = activation
            )
            self.layers.append(layer)
            in_channels = out_channels

        # 只映射通道维度，保留卷积得到的空间网格
        self.projection = PatchEmbedding(in_channels, embed_dim, patch_size = 1)

    def forward(self, x):
        for layer_idx, layer in enumerate(self.layers):
            x = layer(x)

        return self.projection(x)


"""
—————————————————————————————————————————— 分类标记 ——————————————————————————————————————————
"""

@MODULES.register("classToken")
class classToken(nn.Module):
    """
        在输入序列前加一个token，用于分类任务，其融合了其他所有特征，相当于一个线性变换
    """

    def __init__(self, embed_dim):
        super().__init__()

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))

    def forward(self, x):
        cls_token = self.cls_token.expand(x.size(0), -1, -1)
        x = torch.cat([cls_token, x], dim = 1)
        return x


"""
—————————————————————————————————————————— 位置编码 ——————————————————————————————————————————
"""

@MODULES.register("PositionEmbedding")
class PositionEmbedding(nn.Module):
    """
        位置编码嵌入，为每个位置加上一个值
    """

    def __init__(self, num_tokens, embed_dim):
        super().__init__()

        self.position = nn.Parameter(torch.zeros(1, num_tokens, embed_dim))
        nn.init.trunc_normal_(self.position, std = 0.02)

    def forward(self, x):
        x = x + self.position

        return x

"""
—————————————————————————————————————————— 时间步嵌入 ——————————————————————————————————————————
"""

@MODULES.register("SinusoidalTimeEmbedding")
class SinusoidalTimeEmbedding(nn.Module):
    """
        使用不同频率的正弦和余弦函数对时间步进行编码

        @param embed_dim 时间编码的特征维度，为正偶数
    """

    def __init__(self, embed_dim):
        super().__init__()

        half_dim = embed_dim // 2

        frequencies = torch.arange(half_dim, dtype = torch.float32)
        frequencies = frequencies * (-math.log(10000) / half_dim)
        frequencies = torch.exp(frequencies)

        self.register_buffer("frequencies", frequencies)

    def forward(self, t):
        x = t.unsqueeze(1) * self.frequencies

        x = torch.cat([torch.sin(x), torch.cos(x)], dim = -1)

        return x

"""
—————————————————————————————————————————— 时间映射 ——————————————————————————————————————————
"""

@MODULES.register("TimeEmbedding")
class TimeEmbedding(nn.Module):
    """
        时间嵌入转换可以学习的特征

        @param embed_dim 时间步编码维度
        @param time_dim 特征编码维度
    """

    default_config = {
        "embedding":{
            "type" : "SinusoidalTimeEmbedding"
        },
        "mlp": {
            "type" : "MLP",
            "activation" : "SiLU",
            "dropout" : 0.0
        }
    }

    def __init__(self, embed_dim, time_dim, embedding, mlp):
        super().__init__()

        self.embedding = build_module(embedding, embed_dim = embed_dim)

        self.mlp = build_module(mlp, embed_dim = embed_dim, hidden_dim = time_dim, out_dim = time_dim)
        
    def forward(self, t):
        x = self.embedding(t)
        x = self.mlp(x)

        return x



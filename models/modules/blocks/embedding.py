from torch import nn
from core import MODULES
import torch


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

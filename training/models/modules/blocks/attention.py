from torch import nn
from core import MODULES
from ..builder import build_module, build_norm


"""
—————————————————————————————————————————— 多头自注意力 ——————————————————————————————————————————
"""

@MODULES.register("MultiHeadSelfAttention")
class MultiHeadSelfAttention(nn.Module):

    def __init__(self, embed_dim, num_heads, qkv_bias):
        super().__init__()

        if num_heads <= 0 or embed_dim % num_heads != 0:
            raise ValueError("num_heads 必须为正整数，且能整除 embed_dim")

        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.qkv = nn.Linear(embed_dim, embed_dim * 3, bias = qkv_bias)

        # 单独保留 Softmax 层，方便通过前向钩子读取每个头的注意力权重
        self.softmax = nn.Softmax(dim = -1)
        self.projection = nn.Linear(embed_dim, embed_dim)

    def forward(self, x):

        B, N, C = x.shape
        qkv = self.qkv(x)

        q, k, v = qkv.chunk(3, dim = -1)


        q = q.reshape(B, N, self.num_heads, self.head_dim)
        k = k.reshape(B, N, self.num_heads, self.head_dim)
        v = v.reshape(B, N, self.num_heads, self.head_dim)

        """
            这里做维度变化，是为了之后主力头内部做点积
        """
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attention = q @ k.transpose(-2, -1)
        attention = attention / (self.head_dim ** 0.5)
        attention = self.softmax(attention)

        x = attention @ v

        x = x.transpose(1, 2)
        x = x.reshape(B, N, C)

        """
            然后将所有的特征再融合一次，不然各个特征都还是独立的
        """
        x = self.projection(x)
        return x


"""
—————————————————————————————————————————— 注意力块 ——————————————————————————————————————————
"""

@MODULES.register("AttentionBlock")
class AttentionBlock(nn.Module):
    """
        对特征图 [B, C, H, W] 或序列 [B, N, C] 计算自注意力，保持输入形状
        in_channels：特征图通道数或每个 Token 的特征维度
        norm：注意力计算前的归一化配置
        attention：自注意力模块配置
    """

    default_config = {
        "norm": {"type": "LayerNorm"},
        "attention": {
            "type": "MultiHeadSelfAttention",
            "num_heads": 4,
            "qkv_bias": True
        }
    }

    def __init__(self, in_channels, norm, attention):
        super().__init__()
        self.norm = build_norm(norm, in_channels)
        self.attention = build_module(attention, embed_dim = in_channels)
        self.out_channels = in_channels

    def forward(self, x):
        # 特征图的每个空间位置对应一个 Token
        shape = x.shape
        if x.ndim == 4:
            x = x.flatten(2).transpose(1, 2)

        identity = x
        x = self.norm(x)
        x = self.attention(x)
        x = x + identity

        if len(shape) == 4:
            x = x.transpose(1, 2).reshape(shape)
        return x

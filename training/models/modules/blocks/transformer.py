from torch import nn
from core import MODULES
from ..builder import build_module, build_norm
from .drop_path import DropPath


"""
—————————————————————————————————————————— Transformer 编码器块 ——————————————————————————————————————————
"""

@MODULES.register("TransformerBlock")
class TransformerBlock(nn.Module):
    """
        embed_dim：嵌入维度
        attention：注意力模块配置
        mlp：前馈网络配置
        norm：注意力和前馈网络各自使用的归一化层配置
        drop_path_rate：两个残差分支分别按此概率独立丢弃
    """

    default_config = {
        "embed_dim": 768,
        "drop_path_rate": 0.0,
        "norm": {"type": "LayerNorm"},
        "attention": {
            "type": "MultiHeadSelfAttention",
            "num_heads": 12,
            "qkv_bias": True
        },
        "mlp": {
            "type": "MLP",
            "hidden_dim": 3072,
            "activation": "GELU",
            "dropout": 0.1
        }
    }

    def __init__(self, embed_dim, attention, mlp, norm, drop_path_rate):
        super().__init__()

        self.norm1 = build_norm(norm, embed_dim)
        self.norm2 = build_norm(norm, embed_dim)

        self.attention = build_module(
            attention, embed_dim = embed_dim
        )
        self.drop_path1 = DropPath(drop_path_rate)

        self.mlp = build_module(
            mlp, embed_dim = embed_dim
        )
        self.drop_path2 = DropPath(drop_path_rate)

    def forward(self, x):
        # 注意力模块
        identity = x
        x = self.norm1(x)
        x = self.attention(x)
        x = self.drop_path1(x)
        x = x + identity

        # 前馈网络
        identity = x
        x = self.norm2(x)
        x = self.mlp(x)
        x = self.drop_path2(x)
        x = x + identity

        return x

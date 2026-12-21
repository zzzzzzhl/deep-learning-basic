from torch import nn
from core import MODULES, builder
from ..blocks import SequentialBlock


"""
—————————————————————————————————————————— ViT 主干网络 ——————————————————————————————————————————
"""

@MODULES.register("ViTBackbone")
class ViTBackbone(nn.Module):
    """
        输入为 Token 序列 [B, N, D]
        embed_dim：每个 Token 的特征维度
        depth：编码器块数量
        block：编码器块配置，每一层独立构建
        layers：按 block1、block2 等名称单独配置编码器块
        norm：最后一个编码器块输出的归一化层配置
        pool：cls 取分类标记，mean 取序列平均值，None 保留全部 Token
    """

    default_config = {
        "embed_dim": 768,
        "depth": 12,
        "layers": {},
        "pool": "cls",
        "block": {"type": "TransformerBlock"},
        "norm": {"type": "LayerNorm"}
    }

    def __init__(self, embed_dim, depth, block, norm, pool, layers):
        super().__init__()

        if pool not in ("cls", "mean", None):
            raise ValueError("ViTBackbone 的 pool 仅支持 cls、mean 或 None")
        self.pool = pool
        if isinstance(block, str):
            block = {"type": block}

        blocks = {}
        for block_idx in range(1, depth + 1):
            blocks[f"block{block_idx}"] = block

        blocks = builder.merge_component_config(blocks, layers)
        self.blocks = SequentialBlock(blocks, embed_dim)
        self.out_channels = self.blocks.out_channels
        self.norm = builder.build_norm(norm, self.out_channels)

    def forward(self, x):
        x = self.blocks(x)
        x = self.norm(x)

        if self.pool == "cls":
            return x[:, 0, :]
        if self.pool == "mean":
            return x.mean(dim = 1)
        return x

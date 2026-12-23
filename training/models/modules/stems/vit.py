from torch import nn
from core import MODULES
from ..builder import build_module


"""
—————————————————————————————————————————— ViT 输入层 ——————————————————————————————————————————
"""

@MODULES.register("ViTStem")
class ViTStem(nn.Module):
    """
        将图片 [B, C, H, W] 转换成 Token 序列 [B, N, D]
        in_channels：图片的输入通道数
        image_size：输入图片的边长
        patch_size：每个图像块的边长
        embed_dim：每个 Token 的特征维度
        patch_embedding：图像分块嵌入配置
        cls_token：分类标记配置，关闭后只保留图像块
        position：位置编码配置，关闭后保留原始序列
    """

    default_config = {
        "in_channels": 3,
        "image_size": 224,
        "patch_size": 16,
        "embed_dim": 768,
        "patch_embedding": {"type": "PatchEmbedding"},
        "cls_token": {"type": "classToken"},
        "position": {"type": "PositionEmbedding"}
    }

    def __init__(self, in_channels, image_size, patch_size, embed_dim,
                 patch_embedding, cls_token, position):
        super().__init__()

        self.patch_embedding = build_module(
            patch_embedding,
            in_channels = in_channels,
            embed_dim = embed_dim,
            patch_size = patch_size
        )

        # 添加分类标记时，位置编码也需要多保留一个位置
        num_tokens = (image_size // patch_size) ** 2
        self.cls_token = None
        if cls_token:
            self.cls_token = build_module(cls_token, embed_dim = embed_dim)
            num_tokens += 1

        self.position = nn.Identity()
        if position:
            self.position = build_module(
                position, num_tokens = num_tokens, embed_dim = embed_dim
            )

    def forward(self, x):
        x = self.patch_embedding(x)
        if self.cls_token is not None:
            x = self.cls_token(x)
        x = self.position(x)
        return x

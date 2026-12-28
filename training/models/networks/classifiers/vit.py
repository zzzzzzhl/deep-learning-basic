from core import MODELS
from core.builder import merge_component_config
from ..base import SequentialModel


"""
—————————————————————————————————————————— ViT 模型组装 ——————————————————————————————————————————
"""

def _build_vit(patch_size, embed_dim, depth, num_heads,
               stem = None, backbone = None, head = None):
    """
        根据图像分块大小和编码器规模组装 ViT
        patch_size：每个图像块的边长
        embed_dim：每个 Token 的特征维度
        depth：编码器块数量
        num_heads：每个编码器块的注意力头数量
        stem、backbone：按需覆盖输入层和主干网络的预设
        head：由任务指定的输出头，省略时返回主干特征
    """
    backbone = backbone or {}
    stem_config = {
        "type": "ViTStem",
        "patch_size": patch_size,
        "embed_dim": backbone.get("embed_dim", embed_dim)
    }

    if isinstance(stem, str):
        stem = {"type": stem}
    stem_config = merge_component_config(stem_config, stem or {})

    # 输入层和编码器共用同一个嵌入维度
    embed_dim = backbone.get("embed_dim", stem_config.get("embed_dim", embed_dim))
    if stem_config.get("embed_dim", embed_dim) != embed_dim:
        raise ValueError("ViT 的 stem 和 backbone 的 embed_dim 必须一致")

    backbone_config = {
        "type": "ViTBackbone",
        "embed_dim": embed_dim,
        "depth": depth,
        "block": {
            "type": "TransformerBlock",
            "attention": {
                "type": "MultiHeadSelfAttention",
                "num_heads": num_heads
            },
            "mlp": {
                "type": "MLP",
                "hidden_dim": embed_dim * 4
            }
        }
    }
    # 没有分类标记时，使用所有图像块的平均特征
    if not stem_config.get("cls_token", stem_config["type"] == "ViTStem"):
        backbone_config["pool"] = "mean"
    backbone_config = merge_component_config(backbone_config, backbone)

    return SequentialModel(
        stem = stem_config,
        backbone = backbone_config,
        head = head
    )


"""
—————————————————————————————————————————— 常用 ViT 组合 ——————————————————————————————————————————
"""

@MODELS.register("ViTTiny16", stem = "ViTStem")
def vit_tiny16(**kwargs):
    """
        ViT-Tiny/16，使用 16 × 16 的图像块，每个注意力头分配 64 维特征
    """
    return _build_vit(
        patch_size = 16, embed_dim = 192,
        depth = 12, num_heads = 3, **kwargs
    )


@MODELS.register("ViTSmall16", stem = "ViTStem")
def vit_small16(**kwargs):
    """
        ViT-Small/16，使用 16 × 16 的图像块，包含 12 个编码器块
    """
    return _build_vit(
        patch_size = 16, embed_dim = 384,
        depth = 12, num_heads = 6, **kwargs
    )


@MODELS.register("ViTBase16", stem = "ViTStem")
def vit_base16(**kwargs):
    """
        ViT-Base/16，使用 16 × 16 的图像块，包含 12 个编码器块
    """
    return _build_vit(
        patch_size = 16, embed_dim = 768,
        depth = 12, num_heads = 12, **kwargs
    )


@MODELS.register("ViTLarge16", stem = "ViTStem")
def vit_large16(**kwargs):
    """
        ViT-Large/16，使用 16 × 16 的图像块，包含 24 个编码器块
    """
    return _build_vit(
        patch_size = 16, embed_dim = 1024,
        depth = 24, num_heads = 16, **kwargs
    )


@MODELS.register("ViTHuge14", stem = "ViTStem")
def vit_huge14(**kwargs):
    """
        ViT-Huge/14，使用 14 × 14 的图像块，包含 32 个编码器块
    """
    return _build_vit(
        patch_size = 14, embed_dim = 1280,
        depth = 32, num_heads = 16, **kwargs
    )

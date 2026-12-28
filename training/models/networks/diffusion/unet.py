from core import MODELS
from models.modules.builder import build_module
from ..base import SequentialModel

"""
—————————————————————————————————————————— U-Net 去噪网络 ——————————————————————————————————————————
"""

@MODELS.register("unet")
class UNet(SequentialModel):
    """
        @param embedding 时间嵌入配置
        @param stem 输入层配置
        @param backbone 主干网络配置
        @param head 噪声预测头配置
    """

    default_config = {
        "embedding" : {
            "type" : "TimeEmbedding",
            "embed_dim" : 128,
            "time_dim" : 512,
        },
        "stem" : {
            "type" : "ConvBlock",
            "out_channels" : 64,
            "activation" : None
        },
        "backbone" : {
            "type" : "UNetBackbone"
        },
        "head" : {
            "type" : "NoisePredictionHead"
        }
    }

    def __init__(self, embedding, stem, backbone, head):
        # 时间嵌入决定条件维度，预测噪声的通道数与输入图片一致
        backbone["conditional_dim"] = embedding["time_dim"]
        head["out_channels"] = stem["in_channels"]

        super().__init__(backbone, head, stem)
        self.embedding = build_module(embedding)

    def forward(self, x, t):

        condition = self.embedding(t)
        x = self.stem(x)
        x = self.backbone(x, condition)
        x = self.head(x)

        return x

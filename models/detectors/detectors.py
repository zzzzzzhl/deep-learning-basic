from torch import nn
from core import MODELS, builder
from utils.ops import yolov1_encoder
from utils.ops import yolov1_encoder, yolov1_decoder

@MODELS.register("yolov1")
class YOLOv1(nn.Module):
    def __init__(self, backbone, head):
        super().__init__()

        self.backbone = builder.build_module(backbone)

        self.head = builder.build_module(
            head,
            in_channels=self.backbone.out_channels
        )

    def forward(self, x):
        x = self.backbone(x)
        x = self.head(x)
        return x

    def encode_targets(self, targets, image_size):
        """将真实标签编码为 YOLOv1 所需的格式。"""

        return yolov1_encoder(
            targets,
            image_size,
            grid_size=self.head.grid_size,
            num_classes=self.head.num_classes
        )
    
    def decode(self, predictions):
        """
            将模型预测结果解码为边界框和类别得分
        """
        return yolov1_decoder(
            predictions,
            num_classes = self.head.num_classes
        )

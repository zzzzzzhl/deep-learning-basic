from core import MODELS
from ..base import SequentialModel


"""
—————————————————————————————————————————— YOLOv1 卷积配置 ——————————————————————————————————————————
"""

def _conv(out_channels, kernel_size = 3, **kwargs):
    """
        生成单个卷积块的配置，输入通道数由上一层的输出自动推算
    """
    config = {
        "type": "ConvBlock",
        "out_channels": out_channels,
        "kernel_size": kernel_size,
        "padding": kernel_size // 2,
        "norm": "BatchNorm2d",
        "activation": {
            "type": "LeakyReLU",
            "negative_slope": 0.1
        }
    }
    config.update(kwargs)
    return config


"""
—————————————————————————————————————————— YOLOv1 模型 ——————————————————————————————————————————
"""

@MODELS.register("yolov1")
class YOLOv1(SequentialModel):
    """
        默认使用 24 层卷积和 YOLOv1 检测头，类别数由 head.num_classes 指定
        输入层由 stem 配置，其余卷积层可在 backbone.layers 中按名称单独覆盖
    """

    default_config = {
        # 第一阶段
        "stem": _conv(64, 7, in_channels = 3, stride = 2, pool = True),
        "backbone": {
            "type": "Darknet",
            "layers": {
                # 第二阶段
                "conv2": _conv(192, pool = True),

                # 第三阶段
                "conv3": _conv(128, 1),
                "conv4": _conv(256),
                "conv5": _conv(256, 1),
                "conv6": _conv(512, pool = True),

                # 第四阶段，交替使用 1 × 1 和 3 × 3 卷积
                "conv7": _conv(256, 1),
                "conv8": _conv(512),
                "conv9": _conv(256, 1),
                "conv10": _conv(512),
                "conv11": _conv(256, 1),
                "conv12": _conv(512),
                "conv13": _conv(256, 1),
                "conv14": _conv(512),
                "conv15": _conv(512, 1),
                "conv16": _conv(1024, pool = True),

                # 第五阶段，从第 21 层开始不再使用批归一化
                "conv17": _conv(512, 1),
                "conv18": _conv(1024),
                "conv19": _conv(512, 1),
                "conv20": _conv(1024),
                "conv21": _conv(1024, norm = None),
                "conv22": _conv(1024, stride = 2, norm = None),

                # 第六阶段
                "conv23": _conv(1024, norm = None),
                "conv24": _conv(1024, norm = None)
            }
        },
        "head": {
            "type": "YOLOv1Head"
        }
    }

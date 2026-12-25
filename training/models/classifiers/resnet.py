from core import MODELS
from core.builder import merge_component_config
from ..base import SequentialModel


"""
—————————————————————————————————————————— 自定义残差网络 ——————————————————————————————————————————
"""

@MODELS.register("resnet")
class ResNet(SequentialModel):
    """
        将输入层、残差主干和可选的输出头组装为完整模型
        stem：输入层配置
        backbone：各阶段的残差块、输出通道数、重复次数、步长和局部配置
        head：输出头配置，省略时返回主干特征图
    """

    def __init__(self, stem, backbone, head = None):
        super().__init__(stem = stem, backbone = backbone, head = head)


"""
—————————————————————————————————————————— 常用残差网络组合 ——————————————————————————————————————————
"""

def _build_resnet(block, repeats,
                  stem = None, backbone = None, head = None):
    """
        按残差块类型和各阶段的重复次数组装 ResNet
        block：残差块名称
        repeats：每个阶段的残差块数量
        stem、backbone：按需覆盖输入层和主干网络的预设
        head：由任务指定的输出头
    """
    # 标准 ResNet 输入层，卷积和最大池化各将宽高缩小一半
    stem_config = {
        "type": "ConvBlock",
        "in_channels": 3,
        "out_channels": 64,
        "kernel_size": 7,
        "stride": 2,
        "padding": 3,
        "norm": "BatchNorm2d",
        "activation": "ReLU",
        "pool": {
            "type": "MaxPool2d",
            "kernel_size": 3,
            "stride": 2,
            "padding": 1
        }
    }
    stem_config = merge_component_config(stem_config, stem or {})

    # 各阶段的默认通道数，具体网络块可以在 layers 中单独修改
    channels = [64, 128, 256, 512]
    if block == "Bottleneck":
        channels = [256, 512, 1024, 2048]

    backbone_config = {
        "type": "ResNetBackbone",
        "block": {"type": block},
        "channels": channels,
        "repeats": repeats,
        "strides": [1, 2, 2, 2]
    }
    backbone_config = merge_component_config(backbone_config, backbone or {})

    return ResNet(stem = stem_config, backbone = backbone_config, head = head)


@MODELS.register("ResNet18", stem = "ConvBlock")
def resnet18(**kwargs):
    """
        18 层残差网络，四个阶段各使用 2 个基础残差块
    """
    return _build_resnet("BasicBlock", [2, 2, 2, 2], **kwargs)


@MODELS.register("ResNet34", stem = "ConvBlock")
def resnet34(**kwargs):
    """
        34 层残差网络，四个阶段分别使用 3、4、6、3 个基础残差块
    """
    return _build_resnet("BasicBlock", [3, 4, 6, 3], **kwargs)


@MODELS.register("ResNet50", stem = "ConvBlock")
def resnet50(**kwargs):
    """
        50 层残差网络，四个阶段分别使用 3、4、6、3 个瓶颈残差块
    """
    return _build_resnet("Bottleneck", [3, 4, 6, 3], **kwargs)


@MODELS.register("ResNet101", stem = "ConvBlock")
def resnet101(**kwargs):
    """
        101 层残差网络，四个阶段分别使用 3、4、23、3 个瓶颈残差块
    """
    return _build_resnet("Bottleneck", [3, 4, 23, 3], **kwargs)


@MODELS.register("ResNet152", stem = "ConvBlock")
def resnet152(**kwargs):
    """
        152 层残差网络，四个阶段分别使用 3、8、36、3 个瓶颈残差块
    """
    return _build_resnet("Bottleneck", [3, 8, 36, 3], **kwargs)

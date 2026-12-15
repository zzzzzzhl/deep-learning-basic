import numpy as np
import torch

from PIL import Image
from torchvision.transforms import functional as F
from core import TRANSFORMS
import torch.nn.functional as NF

__all__ = ["image_transform", "random_noise"]

"""
—————————————————————————————————————————— 数据预处理库，所有的数据变换等都可以放在这里 ————————————————————————————————————————
"""

def image_transform(sample, transform):
    """对样本中的图片执行变换，原样返回标注。"""
    image, target = sample
    image = transform(image)
    return image, target


"""
—————————————————————————————————————————— 通用变换内容 ————————————————————————————————————————
"""

@TRANSFORMS.register("ToTensorAll")
def to_tensor_all(data):
    """
        将输入变成tensor格式, 支持所有输入格式
    """
     # 已经是 Tensor
    if isinstance(data, torch.Tensor):
        return data

    # PIL 图片
    if isinstance(data, Image.Image):
        return F.to_tensor(data)

    # NumPy 数组
    if isinstance(data, np.ndarray):
        return torch.from_numpy(data)

    # 数字
    if isinstance(data, (int, float)):
        return torch.tensor(data)

    # 字典
    if isinstance(data, dict):
        result = {}

        for key, value in data.items():
            result[key] = to_tensor_all(value)

        return result

    # 列表和元组
    if isinstance(data, (list, tuple)):
        try:
            return torch.as_tensor(data)
        except (TypeError, ValueError, RuntimeError):
            result = []

            for item in data:
                result.append(to_tensor_all(item))

            return type(data)(result)

    # 其他类型保持不变
    return data


@TRANSFORMS.register("RandomNoise")
def random_noise(data, std=0.1, mean=0.0):
    """
        给任意形状的浮点张量添加高斯噪声。
        std 是噪声的标准差，mean 是噪声的均值。
    """
    noise = torch.randn_like(data) * std + mean
    return data + noise

@TRANSFORMS.register("Interpolate")
def interpolate(data, size, mode="nearest"):
    """
        对输入缩放，输入参数
        输入数据，目标大小，插值算法
    """
    return NF.interpolate(data, size=size, mode=mode)

"""
—————————————————————————————————————————— 检测的变换 ————————————————————————————————————————
"""

@TRANSFORMS.register("DetectionResize")
def detection_resize(sample, size, mode="bilinear"):
    """
        目标检测框缩放，根据宽高计算缩放比例，然后缩放
    """

    image, target = sample

    old_h, old_w = image.shape[-2:]

    image = interpolate(image.unsqueeze(0), size, mode)
    image = image.squeeze(0)

    new_h, new_w = image.shape[-2:]

    scale_x = new_w / old_w
    scale_y = new_h / old_h

    boxes = target["boxes"]
    scale = boxes.new_tensor([scale_x, scale_y, scale_x, scale_y])

    target = target.copy()
    target["boxes"] = boxes * scale

    return image, target
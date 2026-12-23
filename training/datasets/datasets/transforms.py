from functools import partial

import numpy as np
import torch

from PIL import Image
from torchvision import transforms as T
from torchvision.transforms import Compose, InterpolationMode, functional as F, v2
from core import Config, TRANSFORMS, builder
import torch.nn.functional as NF

__all__ = [
    "RandomChoice", "RandomApply", "Normalize",
    "build_transform", "image_transform", "random_noise", "to_tensor_all", "interpolate",
    "random_scale", "random_translate", "random_exposure", "random_saturation",
    "detection_resize", "detection_random_scale", "detection_random_translate",
]


"""
—————————————————————————————————————————— 预处理流程组装 ——————————————————————————————————————————
"""

def build_transform(configs, context = None):
    """
        单样本和批次共用变换流程，注册的变换接收完整输入，其余变换只处理图片
    """
    if configs is None or callable(configs):
        return configs

    steps = []
    for config in configs:
        step = _build_transform(config, context)
        steps.append(step)

    return Compose(steps)


"""
—————————————————————————————————————————— 组合变换 ——————————————————————————————————————————
"""

@TRANSFORMS.register("RandomChoice")
class RandomChoice(T.RandomChoice):
    """
        从子变换中随机选择一个执行
    """
    def __init__(self, transforms, **params):
        choices = build_transform(transforms)
        super().__init__(choices.transforms, **params)


@TRANSFORMS.register("RandomApply")
class RandomApply(T.RandomApply):
    """
        按概率依次执行整组子变换
    """
    def __init__(self, transforms, **params):
        steps = build_transform(transforms)
        super().__init__(steps.transforms, **params)


"""
—————————————————————————————————————————— 批次变换 ——————————————————————————————————————————
"""

# 同时混合图片和标签，直接接收组装后的完整批次
TRANSFORMS.register("CutMix")(v2.CutMix)
TRANSFORMS.register("MixUp")(v2.MixUp)


"""
—————————————————————————————————————————— 通用数据变换 ——————————————————————————————————————————
"""

def image_transform(sample, transform, **kwargs):
    """
        支持单独的输入和带标注的样本，只变换输入，原样返回标注。
    """
    if not isinstance(sample, (tuple, list)):
        return transform(sample, **kwargs)

    image, target = sample
    image = transform(image, **kwargs)
    return image, target


@TRANSFORMS.register("Normalize")
class Normalize(T.Normalize):
    """
        按通道归一化图片，保留原始标注
    """

    default_config = {
        "inplace": False
    }

    def __init__(self, **params):
        if "mean" not in params or "std" not in params:
            raise ValueError("缺少归一化参数，请在 Normalize 中配置 mean 和 std 或加载包含它们的权重")

        super().__init__(**params)

    @classmethod
    def prepare_data(cls, params, data, dataset):
        """
            只从划分后的训练集统计缺失值，保存本次训练使用的均值和标准差
        """
        from .utils import compute_mean_std

        params = Config.merge_config(cls.build_params(params, data), params)
        if "mean" not in params or "std" not in params:
            mean, std = compute_mean_std(dataset)
            params = Config.merge_config({"mean": mean, "std": std}, params)

        data["normalize"] = {"mean": params["mean"], "std": params["std"]}

    @staticmethod
    def build_params(params, data):
        """
            提供训练集或权重中的统计值作为动态默认参数
        """
        return data.get("normalize") or {}

    def forward(self, sample):
        return image_transform(sample, super().forward)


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
def random_noise(data, std = 0.1, mean = 0.0):
    """
        给任意形状的浮点张量添加高斯噪声，保留样本的标签。
        std 是噪声的标准差，mean 是噪声的均值。
    """
    return image_transform(data, _add_noise, std = std, mean = mean)

@TRANSFORMS.register("Interpolate")
def interpolate(data, size, mode = "nearest"):
    """
        对张量进行插值，传入带标注的样本时只缩放图片。
    """
    if isinstance(data, (tuple, list)):
        return image_transform(data, _resize_image, size = size, mode = mode)
    return NF.interpolate(data, size = size, mode = mode)

@TRANSFORMS.register("RandomScale")
def random_scale(image, max_ratio):
    """
        随机放大或缩小图片，保持输出尺寸不变。
    """
    scale = _sample_scale(max_ratio)
    return image_transform(image, _affine, scale = scale, dx = 0, dy = 0)

@TRANSFORMS.register("RandomTranslate")
def random_translate(image, max_ratio):
    """
        分别按图片宽高的比例随机水平、垂直平移。
    """
    return image_transform(image, _translate, max_ratio = max_ratio)

@TRANSFORMS.register("RandomExposure")
def random_exposure(image, max_factor):
    """
        调整 HSV 的明度 V，等比例缩放 RGB 三个通道。
    """
    factor = _random_factor(max_factor)
    return image_transform(image, _adjust_exposure, factor = factor)

@TRANSFORMS.register("RandomSaturation")
def random_saturation(image, max_factor):
    """
        调整 HSV 的饱和度 S，保持色调和明度不变。
    """
    factor = _random_factor(max_factor)
    return image_transform(image, _adjust_saturation, factor = factor)


"""
—————————————————————————————————————————— 同步变换图片和检测框 ——————————————————————————————————————————
"""

@TRANSFORMS.register("DetectionResize")
def detection_resize(sample, size, mode = "bilinear"):
    """
        目标检测框缩放，根据宽高计算缩放比例，然后缩放
    """

    image, target = sample

    old_h, old_w = image.shape[-2:]

    image = _resize_image(image, size, mode)

    new_h, new_w = image.shape[-2:]

    scale_x = new_w / old_w
    scale_y = new_h / old_h

    boxes = target["boxes"]
    if not boxes.is_floating_point():
        boxes = boxes.float()
    scale = boxes.new_tensor([scale_x, scale_y, scale_x, scale_y])

    target = target.copy()
    target["boxes"] = boxes * scale

    return image, target

@TRANSFORMS.register("DetectionRandomScale")
def detection_random_scale(sample, max_ratio):
    """
        用同一个随机比例缩放图片和检测框。
    """
    scale = _sample_scale(max_ratio)
    return _detection_affine(sample, scale, 0, 0)

@TRANSFORMS.register("DetectionRandomTranslate")
def detection_random_translate(sample, max_ratio):
    """
        用同一组随机偏移量平移图片和检测框。
    """
    image, _ = sample
    dx, dy = _sample_translation(image, max_ratio)
    return _detection_affine(sample, 1, dx, dy)


"""
—————————————————————————————————————————— 内部辅助函数 ——————————————————————————————————————————
"""

def _build_transform(config, context):
    """
        注册的变换接收完整样本，torchvision 内置变换只处理图片
    """
    if isinstance(config, str):
        config = {"type": config}

    name = config["type"]
    if "transforms" in config:
        config = config.copy()
        config["transforms"] = build_transform(config["transforms"], context)

    step = builder.build(config, TRANSFORMS, context = context)
    if name in TRANSFORMS:
        return step

    return partial(image_transform, transform = step)


def _add_noise(data, std, mean):
    """
        生成与输入张量形状相同的高斯噪声并相加。
    """
    noise = torch.randn_like(data) * std + mean
    return data + noise

def _resize_image(image, size, mode):
    """
        为单张图片补上批次维度，缩放后移除。
    """
    image = NF.interpolate(image.unsqueeze(0), size = size, mode = mode)
    return image.squeeze(0)

def _translate(image, max_ratio):
    """
        根据图片大小生成随机偏移量并平移图片。
    """
    dx, dy = _sample_translation(image, max_ratio)
    return _affine(image, 1, dx, dy)

def _affine(image, scale, dx, dy):
    """
        以图片中心为原点缩放，再平移，保持输出尺寸不变。
    """
    return F.affine(
        image,
        angle = 0,
        translate = [dx, dy],
        scale = scale,
        shear = 0,
        interpolation = InterpolationMode.BILINEAR
    )

def _sample_scale(max_ratio):
    """
        根据最大缩放比例，随机生成缩放倍数
    """
    if not 0 <= max_ratio < 1:
        raise ValueError("缩放比例 max_ratio 应在 [0, 1) 内")
    return torch.empty(()).uniform_(1 - max_ratio, 1 + max_ratio).item()

def _sample_translation(image, max_ratio):
    """
        根据图片的宽高和最大平移比例，随机生成水平和垂直方向的偏移量
    """
    if not 0 <= max_ratio <= 1:
        raise ValueError("平移比例 max_ratio 应在 [0, 1] 内")
    height, width = image.shape[-2:]

    max_dx = int(width * max_ratio)
    max_dy = int(height * max_ratio)

    dx = torch.randint(-max_dx, max_dx + 1, ()).item()
    dy = torch.randint(-max_dy, max_dy + 1, ()).item()

    return dx, dy

def _random_factor(max_factor):
    """
        等概率选择增强或减弱，减弱时使用倍率的倒数。
    """
    if max_factor < 1:
        raise ValueError("max_factor 应大于或等于 1")

    factor = torch.empty(()).uniform_(1, max_factor).item()

    if torch.rand(()).item() < 0.5:
        return 1 / factor
    return factor

def _adjust_exposure(image, factor):
    """
        按指定倍数调整明度，保持 RGB 三个通道的比例。
    """
    value = image.amax(dim = -3, keepdim = True)
    new_value = (value * factor).clamp(max = 1)
    gain = new_value / value.clamp_min(torch.finfo(image.dtype).tiny)
    return (image * gain).clamp(0, 1)

def _adjust_saturation(image, factor):
    """
        按指定倍数调整饱和度，保持明度不变。
    """
    value = image.amax(dim = -3, keepdim = True)

    # 色度等于 V * S，最大值为 V。
    chroma = value - image.amin(dim = -3, keepdim = True)
    new_chroma = torch.minimum(chroma * factor, value)
    gain = new_chroma / chroma.clamp_min(torch.finfo(image.dtype).tiny)
    image = value - (value - image) * gain

    return image.clamp(0, 1)

def _detection_affine(sample, scale, dx, dy):
    """
        以图片中心为原点缩放，再平移，同步更新像素坐标格式的 xyxy 框。
    """
    image, target = sample
    height, width = image.shape[-2:]
    image = _affine(image, scale, dx, dy)

    boxes = target["boxes"]
    center = boxes.new_tensor([width / 2, height / 2, width / 2, height / 2])
    offset = boxes.new_tensor([dx, dy, dx, dy])
    boxes = (boxes - center) * scale + center + offset

    # 裁掉超出图片的部分，完全移出图片的框和标签一起删除。
    boxes[:, 0::2].clamp_(0, width)
    boxes[:, 1::2].clamp_(0, height)
    keep = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])

    target = target.copy()
    target["boxes"] = boxes[keep]
    target["labels"] = target["labels"][keep]
    return image, target

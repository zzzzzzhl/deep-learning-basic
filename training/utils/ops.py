"""
    可复用的坐标、几何和张量计算
"""

import math

import torch


"""
—————————————————————————————————————————— 边界框坐标转换 ——————————————————————————————————————————
"""

def xywh_to_xyxy(boxes):
    """
        将中心点和宽高转换为左上角和右下角坐标
        输入的最后一个维度是位置信息，xywh
        :的语法【开始位置:结束位置:步长】
    """
    xy = boxes[..., :2]
    wh = boxes[..., 2:]

    left_top = xy - wh / 2
    right_bottom = xy + wh / 2

    return torch.cat([left_top, right_bottom], dim = -1)


def xyxy_to_xywh(boxes):
    """将左上角和右下角坐标转换为中心点和宽高。"""
    center = (boxes[..., :2] + boxes[..., 2:]) / 2
    return torch.cat([center, box_size(boxes)], dim = -1)


def _box_scale(boxes, image_size):
    height, width = image_size
    return boxes.new_tensor([width, height, width, height])


def normalize_boxes(boxes, image_size):
    """
        将像素坐标转换为归一化坐标
        boxes：边界框坐标，格式为 xyxy 或 xywh
        image_size：图片的高度和宽度
    """
    return boxes / _box_scale(boxes, image_size)


def denormalize_boxes(boxes, image_size):
    """将归一化的 xyxy 坐标还原为像素坐标。"""
    return boxes * _box_scale(boxes, image_size)


"""
—————————————————————————————————————————— 边界框几何计算 ——————————————————————————————————————————
"""

def box_size(boxes):
    """计算 xyxy 框的宽高，保留坐标之差的正负号。"""
    return boxes[..., 2:] - boxes[..., :2]


def valid_box_mask(boxes):
    """返回宽高均为正数的 xyxy 框对应的布尔掩码。"""
    return (boxes[..., 2:] > boxes[..., :2]).all(dim = -1)


def box_area(boxes):
    """计算 xyxy 框的面积，宽高无效时面积为零。"""
    return box_size(boxes).clamp(min = 0).prod(dim = -1)


def box_iou(box1, box2, eps = 1e-6):
    """
        计算两个 xyxy 框的交并比，支持广播
        交集取两个左上角的较大值和两个右下角的较小值
        clamp表示限制数值范围，prod表示连乘
    """
    left_top = torch.maximum(box1[..., :2], box2[..., :2])
    right_bottom = torch.minimum(box1[..., 2:], box2[..., 2:])

    intersection = (right_bottom - left_top).clamp(min = 0).prod(dim = -1)
    union = box_area(box1) + box_area(box2) - intersection

    return intersection / (union + eps)


def pairwise_iou(pred_boxes, target_boxes):
    """
        计算两组边界框的两两交并比，返回 [N, M] 矩阵
        pred_boxes：[N, 4]
        target_boxes：[M, 4]
    """
    pred_boxes = pred_boxes.unsqueeze(1)
    target_boxes = target_boxes.unsqueeze(0)

    # 不在分母添加偏移量，并集面积为零时返回 0
    return box_iou(pred_boxes, target_boxes, eps = 0).nan_to_num(nan = 0.0)


"""
—————————————————————————————————————————— 数值转换 ——————————————————————————————————————————
"""

def denormalize_image(image, mean, std):
    """按通道还原标准化前的像素值，保留原始取值范围。"""
    mean = image.new_tensor(mean).reshape(-1, 1, 1)
    std = image.new_tensor(std).reshape(-1, 1, 1)
    return image * std + mean


def scale_to_unit(values, low, high):
    """将指定区间线性映射到 [0, 1]。"""
    if high <= low:
        raise ValueError("value_range 的上限必须大于下限")
    return (values - low) / (high - low)


def normalize_by_max(values):
    """非负矩阵按各自的最大值归一化，全零矩阵保持为零。"""
    maximum = values.amax(dim = (-2, -1), keepdim = True)
    return values / maximum.clamp_min(torch.finfo(values.dtype).tiny)


"""
—————————————————————————————————————————— 张量计算 ——————————————————————————————————————————
"""

def mean(values, dim = 0):
    """使用 float32 对指定维度求平均，dim 可以是单个维度或多个维度。"""
    return values.float().mean(dim = dim)


def xy_grid(height, width, device = None):
    """
        生成形状为 [H, W, 2] 的坐标网格，每个位置保存列号 x 和行号 y
        arange 生成行列索引，meshgrid 展开成网格，stack 在最后一维组合坐标
    """
    rows = torch.arange(height, device = device)
    columns = torch.arange(width, device = device)
    grid_y, grid_x = torch.meshgrid(rows, columns, indexing = "ij")
    return torch.stack([grid_x, grid_y], dim = -1)


def square_grid_size(count):
    """返回不超过指定元素数量的最大正方形网格尺寸。"""
    side = math.isqrt(count)
    return side, side


def to_grid(values, grid_size = None, dim = -1):
    """把指定维度展开为高和宽，省略网格尺寸时按正方形排列。"""
    count = values.size(dim)
    if grid_size is None:
        grid_size = square_grid_size(count)

    height, width = grid_size
    if height <= 0 or width <= 0 or height * width != count:
        raise ValueError(f"网格尺寸 {height} × {width} 与长度 {count} 不匹配，请检查 grid_size")
    return values.unflatten(dim, (height, width))


def channel_weighted_sum(features, weights):
    """每个通道乘以对应的权重后求和，支持 [C, H, W] 和 [B, C, H, W]。"""
    return (features * weights[..., None, None]).sum(dim = -3)


"""
—————————————————————————————————————————— 频域计算 ——————————————————————————————————————————
"""

def radial_energy(images, bands):
    """
        对最后两个维度做正交傅里叶变换，按径向频率累加能量，保留批次和通道维度

        @param bands 从直流到对角最高频率划分的等宽频带数
    """
    height, width = images.shape[-2:]
    fy = torch.fft.fftfreq(height, device = images.device)
    fx = torch.fft.fftfreq(width, device = images.device)
    radius = torch.sqrt(fy[:, None].square() + fx.square())
    indices = (radius * math.sqrt(2) * bands).long().clamp_max(bands - 1)

    spectrum = torch.fft.fft2(images.float(), norm = "ortho")
    power = spectrum.abs().square().flatten(-2)
    energy = power.new_zeros((*power.shape[:-1], bands))
    return energy.index_add_(-1, indices.flatten(), power)

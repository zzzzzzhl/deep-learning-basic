"""
    计算库，所有的计算相关的内容可以在这里找到
"""

import torch
from torchvision.ops import batched_nms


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


def grid_to_image(boxes):
    """
        将每一个中心坐标转换成整个图的位置坐标
        arange语法【开始值，结束值，步长】
        meshgrid生成多维坐标，内容都是行号列号
        stack语法按维度叠加，比如【0，0】，【1，1】按最后一个维度变成【【0，1】，【0，1】】 
        reshape语法保持元素数量和顺序不变变成对应的形状
    """
    S = boxes.size(1)

    index = torch.arange(S, device = boxes.device)
    grid_y, grid_x = torch.meshgrid(index, index, indexing = "ij")

    grid = torch.stack([grid_x, grid_y], dim = -1)
    grid = grid.reshape(1, S, S, 1, 2)

    xy = (boxes[..., :2] + grid) / S
    wh = boxes[..., 2:]

    return torch.cat([xy, wh], dim=-1)


def normalize_boxes(boxes, image_size):
    """
        将像素坐标转换为归一化坐标
        boxes：边界框坐标，格式为xyxy
        image_size：图片的高度和宽度
    """
    height, width = image_size

    scale = boxes.new_tensor([
        width, height, width, height
    ])

    return boxes / scale


"""
—————————————————————————————————————————— 交并比计算 ——————————————————————————————————————————
"""

def box_iou(box1, box2, eps = 1e-6):
    """
        IOU计算交际面积
        交际坐标找两个左上角靠右靠下的，右下角靠左靠上的
        clamp表示限制数值范围，prod表示连乘
    """
    left_top = torch.maximum(box1[..., :2], box2[..., :2])
    right_bottom = torch.minimum(box1[..., 2:], box2[..., 2:])

    wh = (right_bottom - left_top).clamp(min=0)
    intersection = wh[..., 0] * wh[..., 1]

    area1 = (box1[..., 2:] - box1[..., :2]).clamp(min=0).prod(dim=-1)
    area2 = (box2[..., 2:] - box2[..., :2]).clamp(min=0).prod(dim=-1)

    union = area1 + area2 - intersection

    return intersection / (union + eps)


def pairwise_iou(pred_boxes, target_boxes):
    """
        计算每个预测框与每个真实框之间的IoU
        pred_boxes：[N, 4]
        target_boxes：[M, 4]
    """
    pred_boxes = pred_boxes.unsqueeze(1)
    target_boxes = target_boxes.unsqueeze(0)

    # 匹配时保留恰好等于阈值的 IoU，零面积框按 0 处理
    return box_iou(pred_boxes, target_boxes, eps = 0).nan_to_num(nan = 0.0)


"""
—————————————————————————————————————————— 检测后处理 ——————————————————————————————————————————
"""

def detection_postprocess(boxes, scores, threshold, iou_threshold):
    """
        对一个批次的检测结果进行后处理
    """
    results = []

    for image_boxes, image_scores in zip(boxes, scores, strict = True):
        # 归一化坐标限制在图片内，排除宽高无效的框
        image_boxes = image_boxes.clamp(0, 1)
        valid = (image_boxes[:, 2:] > image_boxes[:, :2]).all(dim = 1)
        image_boxes = image_boxes[valid]
        image_scores = image_scores[valid]

        # 得分过滤
        image_boxes, confidences, labels = filter_boxes(
            image_boxes, image_scores, threshold
        )

        # 非极大值抑制
        image_boxes, confidences, labels = non_max_suppression(
            image_boxes, confidences, labels, iou_threshold
        )

        results.append({
            "boxes": image_boxes,
            "scores": confidences,
            "labels": labels
        })

    return results


def filter_boxes(boxes, scores, threshold = 0.5):
    """
        根据检测得分过滤单张图片的候选框
        boxes：边界框坐标
        scores：各类别检测得分
        threshold：检测得分阈值。None 表示为 AP 保留所有类别的候选得分
    """
    if threshold is None:
        box_indices, labels = torch.where(torch.isfinite(scores))
        return boxes[box_indices], scores[box_indices, labels], labels

    confidences, labels = scores.max(dim = -1)

    mask = confidences >= threshold

    boxes = boxes[mask]
    confidences = confidences[mask]
    labels = labels[mask]

    return boxes, confidences, labels


def non_max_suppression(boxes, confidences, labels, iou_threshold = 0.5):
    """
        按类别进行非极大值抑制
        boxes：边界框坐标
        confidences：检测得分
        labels：类别标签
        iou_threshold：重叠度阈值
    """
    keep = batched_nms(
        boxes,
        confidences,
        labels,
        iou_threshold
    )

    return boxes[keep], confidences[keep], labels[keep]


"""
—————————————————————————————————————————— 预测框与真实框匹配 ——————————————————————————————————————————
"""

def match_boxes(prediction, target, iou_threshold = 0.5):
    """
        匹配单张图片的预测框和真实框
        两者必须使用相同的坐标格式和尺度
    """
    pred_boxes = prediction["boxes"]
    pred_labels = prediction["labels"]
    scores = prediction["scores"]

    target_boxes = target["boxes"]
    target_labels = target["labels"]

    device = pred_boxes.device

    correct = torch.zeros(len(pred_boxes), dtype = torch.bool, device = device)
    matched = torch.zeros(len(target_boxes), dtype = torch.bool, device = device)

    if len(target_boxes) == 0 or len(pred_boxes) == 0:
        return correct

    ious = pairwise_iou(pred_boxes, target_boxes)

    # 先排除不可能匹配的候选框，保留其误检标记
    same_class = pred_labels.unsqueeze(1) == target_labels.unsqueeze(0)
    candidates = same_class & (ious >= iou_threshold)
    indices = torch.where(candidates.any(dim = 1))[0]
    indices = indices[scores[indices].argsort(descending = True, stable = True)]

    for index in indices:
        valid = candidates[index] & ~matched

        if not valid.any():
            continue

        current_ious = ious[index].masked_fill(~valid, -1)
        best_index = current_ious.argmax()
        correct[index] = True
        matched[best_index] = True

    return correct

"""
—————————————————————————————————————————— Grad-CAM 计算 ——————————————————————————————————————————
"""

def grad_cam(features, gradients):
    weights = gradients.mean(dim = (2, 3), keepdim = True)

    heatmap = features * weights

    heatmap = heatmap.sum(dim = 1)

    heatmap = torch.relu(heatmap)

    return heatmap

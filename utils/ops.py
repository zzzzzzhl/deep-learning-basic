"""
    计算库，所有的计算相关的内容可以在这里找到
"""

import torch
from torchvision.ops import batched_nms

"""
—————————————————————————————————————————— yolo计算相关 ————————————————————————————————————————
"""

"""
—————————————————————————————————————————— yoloV1 ————————————————————————————————————————
"""

def xywh_to_xyxy(boxes):
    """
        坐标转换，yolov1中用到，将中心宽高转换为左上右下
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

def yolov1_encoder(targets, image_size, grid_size, num_classes):
    """将一个批次的原始检测标签编码为 YOLOv1 网格标签。"""

    N = len(targets)
    S = grid_size
    C = num_classes

    height, width = image_size
    device = targets[0]["boxes"].device

    encoded = torch.zeros((N, S, S, C + 5), device=device)

    # 遍历每张图片
    for i, target in enumerate(targets):
        boxes = target["boxes"]
        labels = target["labels"]

        # 遍历每个真实框
        for box, label in zip(boxes, labels):
            xmin, ymin, xmax, ymax = box

            # 计算归一化中心点和宽高
            x = (xmin + xmax) / 2 / width
            y = (ymin + ymax) / 2 / height
            w = (xmax - xmin) / width
            h = (ymax - ymin) / height

            # 计算目标所属网格
            col = int(x * S)
            row = int(y * S)

            # 每个网格只保留一个目标
            if encoded[i, row, col, C + 4] == 1:
                continue

            # 计算网格内的相对偏移量
            offset_x = x * S - col
            offset_y = y * S - row

            # 类别独热编码
            encoded[i, row, col, label] = 1

            # 边界框坐标
            encoded[i, row, col, C] = offset_x
            encoded[i, row, col, C + 1] = offset_y
            encoded[i, row, col, C + 2] = w
            encoded[i, row, col, C + 3] = h

            # 存在目标
            encoded[i, row, col, C + 4] = 1

    return encoded

def yolov1_decoder(predictions, num_classes):
    """
        将YOLOv1预测结果转换为边界框和类别得分
    """
    N = predictions.size(0)
    S = predictions.size(1)
    C = num_classes

    pred_classes = predictions[..., :C]
    pred_boxes = predictions[..., C:].reshape(N, S, S, -1, 5)

    pred_xywh = pred_boxes[..., :4]
    pred_conf = pred_boxes[..., 4:5]

    boxes = grid_to_image(pred_xywh)
    boxes = xywh_to_xyxy(boxes)

    scores = pred_classes.unsqueeze(-2) * pred_conf

    boxes = boxes.reshape(N, -1, 4)
    scores = scores.reshape(N, -1, C)

    return boxes, scores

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
        best_iou, best_index = current_ious.max(dim = 0)

        if best_iou >= iou_threshold:
            correct[index] = True
            matched[best_index] = True

    return correct

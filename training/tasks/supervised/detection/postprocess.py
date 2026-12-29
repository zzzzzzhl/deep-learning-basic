import torch
from torchvision.ops import batched_nms

from utils.ops import valid_box_mask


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
        valid = valid_box_mask(image_boxes)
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
    return boxes[mask], confidences[mask], labels[mask]


def non_max_suppression(boxes, confidences, labels, iou_threshold = 0.5):
    """
        按类别进行非极大值抑制
        boxes：边界框坐标
        confidences：检测得分
        labels：类别标签
        iou_threshold：重叠度阈值
    """
    keep = batched_nms(boxes, confidences, labels, iou_threshold)
    return boxes[keep], confidences[keep], labels[keep]

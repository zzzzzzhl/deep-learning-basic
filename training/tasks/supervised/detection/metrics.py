import torch

from core import METRICS
from utils.ops import normalize_boxes, pairwise_iou
from ...metrics import _compute_ap, compute_counts, compute_f1, compute_precision, compute_recall


"""
—————————————————————————————————————————— 目标检测平均精度 ——————————————————————————————————————————
"""

@METRICS.register("DetectionMAP50")
def compute_map(scores, labels, correct, target_labels):
    """
        对整个数据集按类别计算 AP，再对有真实目标的类别取平均。
        scores：所有图片中预测框的检测得分
        labels：预测类别，与 scores 的顺序一致
        correct：每个预测框的匹配结果，计算 mAP@50 时使用 IoU 0.5
        target_labels：所有真实框的类别，包含漏检目标
    """
    scores = torch.as_tensor(scores, device = "cpu")
    labels = torch.as_tensor(labels, device = "cpu")
    correct = torch.as_tensor(correct, dtype = torch.bool, device = "cpu")
    target_labels = torch.as_tensor(target_labels, device = "cpu")

    if scores.ndim != 1 or scores.shape != labels.shape or scores.shape != correct.shape:
        raise ValueError("scores、labels 和 correct 必须是长度相同的一维数据")

    ap_list = []
    for label in torch.unique(target_labels):
        mask = labels == label
        target_count = (target_labels == label).sum().item()
        ap = _compute_ap(scores[mask], correct[mask], target_count)
        ap_list.append(ap)

    if not ap_list:
        return 0.0

    return sum(ap_list) / len(ap_list)


"""
—————————————————————————————————————————— 目标检测匹配统计 ——————————————————————————————————————————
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


def detection_matches(prediction, target, image_size, iou_threshold):
    """
        将真实框转换为归一化坐标，返回每个预测框的匹配结果
    """
    boxes = normalize_boxes(target["boxes"], image_size)
    return match_boxes(prediction, {**target, "boxes": boxes}, iou_threshold)


def detection_counts(prediction, target, image_size, iou_threshold):
    """
        统计单张图片的检测结果
        prediction：后处理得到的归一化预测框、检测得分和类别标签
        target：图片缩放后的真实框像素坐标和类别标签
        image_size：输入图片的高度和宽度
        iou_threshold：预测框与同类别真实框匹配所需的最小 IoU

        每个真实框最多匹配一次。返回当前图片的正确检出数、误检数和漏检数。
    """
    correct = detection_matches(prediction, target, image_size, iou_threshold)

    tp = correct.sum().item()
    predicted_count = len(correct)
    target_count = len(target["boxes"])

    return compute_counts(tp, predicted_count, target_count)


"""
—————————————————————————————————————————— 目标检测指标注册 ——————————————————————————————————————————
"""

# 先累加整个数据集的 TP、FP、FN，再将这三个计数传给各指标函数。
@METRICS.register("DetectionPrecision")
def detection_precision(tp, fp, fn):
    """
        计算目标检测的精确率
        TP：正确检出数量
        FP：误检数量
        FN：漏检数量

        在所有预测框中，成功匹配真实框的比例为 TP / (TP + FP)。
    """
    return compute_precision(tp, fp)


@METRICS.register("DetectionRecall")
def detection_recall(tp, fp, fn):
    """
        计算目标检测的召回率
        TP：正确检出数量
        FP：误检数量
        FN：漏检数量

        在所有真实框中，被正确检出的比例为 TP / (TP + FN)。
    """
    return compute_recall(tp, fn)


@METRICS.register("DetectionF1")
def detection_f1(tp, fp, fn):
    """
        计算目标检测的 F1 分数
        TP：正确检出数量
        FP：误检数量
        FN：漏检数量

        F1 是精确率和召回率的调和平均值，计算公式为 2 × TP / (2 × TP + FP + FN)。
    """
    return compute_f1(tp, fp, fn)

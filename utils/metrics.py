import torch

from core import METRICS
from .ops import match_boxes, normalize_boxes

"""
—————————————————————————————————————————— 分类指标统计 ————————————————————————————————————————
"""

@METRICS.register("Accuracy")
def accuracy(predictions, targets):
    """
        准确率（Accuracy）表示全部样本中有多少比例分类正确。
        predictions：每个样本的各类别得分，形状为 [样本数, 类别数]
        targets：每个样本的真实类别编号，形状为 [样本数]

        每个样本取得分最高的类别作为预测结果。
        返回当前批次的正确样本数和样本总数，累加所有批次后再相除。
    """
    predicted = predictions.argmax(dim=1)
    return (predicted == targets).sum().item(), targets.size(0)


@METRICS.register("Precision")
def precision(predictions, targets):
    """
        按类别统计计算精确率（Precision）所需的数量。
        predictions：每个样本的各类别得分，形状为 [样本数, 类别数]
        targets：每个样本的真实类别编号，形状为 [样本数]

        返回两个按类别编号排列的张量，分别记录预测正确的数量和预测为该类的数量。
        例如模型预测了 6 张猫，其中 4 张确实是猫，猫这一类的两项计数就是 4 和 6。
    """
    classes = predictions.size(1)
    predicted = predictions.argmax(dim=1)
    correct = predicted[predicted == targets]
    return torch.bincount(correct, minlength=classes), torch.bincount(predicted, minlength=classes)


@METRICS.register("Recall")
def recall(predictions, targets):
    """
        按类别统计计算召回率（Recall）所需的数量。
        predictions：每个样本的各类别得分，形状为 [样本数, 类别数]
        targets：每个样本的真实类别编号，形状为 [样本数]

        返回两个按类别编号排列的张量，分别记录预测正确的数量和实际属于该类的数量。
        例如真实有 5 张猫，模型认出了 4 张，猫这一类的两项计数就是 4 和 5。
    """
    classes = predictions.size(1)
    predicted = predictions.argmax(dim=1)
    correct = predicted[predicted == targets]
    return torch.bincount(correct, minlength=classes), torch.bincount(targets, minlength=classes)


"""
—————————————————————————————————————————— 通用指标计算 ————————————————————————————————————————
"""

def compute_ratio(correct, total):
    """
        根据累计计数计算比值。计算整个数据集的指标时，先累加各批次的计数再调用。
        correct：分子，例如预测正确的数量
        total：分母，例如样本总数

        输入数字时直接相除，分母为零时返回 0。
        输入各类别的计数张量时，先计算每个类别的比值，再取算术平均值（宏平均）。
        分母为零的类别按 0 计入平均值，每个类别的权重相同。
    """
    if torch.is_tensor(total):
        return (correct / total.clamp(min=1)).mean().item()
    return correct / total if total else 0.0


def compute_counts(tp, predicted_count, target_count):
    """
        统计正样本的预测情况
        tp：正确预测的正样本数量
        predicted_count：预测为正样本的数量
        target_count：真实正样本数量

        返回 tp、fp、fn。以目标检测为例，每个真实框最多匹配一次。
        TP（真正例）是匹配成功的预测框数。
        FP（假正例）是未匹配成功的预测框数，即误检数。
        FN（假负例）是没有被匹配到的真实框数，即漏检数。

        例如预测了 6 个框，真实有 5 个框，成功匹配 4 个，返回 (4, 2, 1)。
    """
    fp = predicted_count - tp
    fn = target_count - tp

    return tp, fp, fn


def compute_precision(tp, fp):
    """
        计算精确率（Precision），衡量模型判为正样本的结果中有多少比例确实是正样本。
        tp：正确检出的数量
        fp：误检的数量

        精确率 = TP / (TP + FP)
        例如正确检出 4 个，误检 2 个，精确率为 4 / 6 ≈ 66.7%。
    """
    return compute_ratio(tp, tp + fp)


def compute_recall(tp, fn):
    """
        计算召回率（Recall），衡量真实目标中有多少比例被模型正确检出。
        tp：正确检出的数量
        fn：漏检的数量

        召回率 = TP / (TP + FN)
        例如正确检出 4 个，漏检 1 个，召回率为 4 / 5 = 80%。
    """
    return compute_ratio(tp, tp + fn)


def compute_f1(tp, fp, fn):
    """
        计算 F1 分数，即精确率和召回率的调和平均值。误检和漏检都会降低分数。
        tp：正确检出的数量
        fp：误检的数量
        fn：漏检的数量

        F1 = 2 × TP / (2 × TP + FP + FN)
        例如正确检出 4 个，误检 2 个，漏检 1 个，F1 为 8 / 11 ≈ 72.7%。
        输入各类别的计数张量时，先分别计算各类别的 F1，再取平均值。
    """
    return compute_ratio(2 * tp, 2 * tp + fp + fn)


def compute_ap(scores, correct, target_count):
    """
        计算单个类别的平均精度（AP），采用全点插值法。
        scores：整个数据集中该类别的预测得分，形状为 [N]
        correct：每个预测框是否匹配成功，顺序与 scores 一致，形状为 [N]
        target_count：整个数据集中该类别的真实目标总数，包含漏检的目标

        没有预测框或真实目标时返回 0。计算 mAP 时应跳过没有真实目标的类别。
    """
    scores = torch.as_tensor(scores, device = "cpu")
    correct = torch.as_tensor(correct, dtype = torch.bool, device = "cpu")

    if scores.ndim != 1 or correct.shape != scores.shape:
        raise ValueError("scores 和 correct 必须是长度相同的一维数据")

    if target_count < correct.sum().item():
        raise ValueError("匹配成功的预测框数量不能超过真实目标总数")

    if target_count == 0 or len(scores) == 0:
        return 0.0

    # 按得分从高到低排列，得分相同时保留原顺序
    indices = scores.argsort(descending = True, stable = True)
    correct = correct[indices]

    # 依次加入预测框，计算每个位置的累计精确率
    tp = correct.cumsum(dim = 0)
    predicted_count = torch.arange(1, len(scores) + 1, dtype = torch.float64)
    precision = tp / predicted_count

    # 从后往前取最大值，得到每个召回率位置的插值精确率
    reversed_precision = precision.flip(0)
    max_precision = reversed_precision.cummax(dim = 0).values
    interpolated_precision = max_precision.flip(0)

    # 每次正确检出，召回率增加 1 / target_count，误检时召回率不变
    ap = interpolated_precision[correct].sum() / target_count
    return ap.item()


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
        ap = compute_ap(scores[mask], correct[mask], target_count)
        ap_list.append(ap)

    if not ap_list:
        return 0.0

    return sum(ap_list) / len(ap_list)


"""
—————————————————————————————————————————— 目标检测匹配统计 ————————————————————————————————————————
"""

def detection_matches(prediction, target, image_size, iou_threshold):
    """
        将真实框转换为归一化坐标，返回每个预测框的匹配结果
    """
    target = target.copy()
    target["boxes"] = normalize_boxes(target["boxes"], image_size)
    return match_boxes(prediction, target, iou_threshold)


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
—————————————————————————————————————————— 目标检测指标注册 ————————————————————————————————————————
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

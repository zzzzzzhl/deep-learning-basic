import torch

from core import METRICS


@METRICS.register("Accuracy")
def accuracy(predictions, targets):
    """返回分类正确的数量和样本总数。"""
    predicted = predictions.argmax(dim=1)
    return (predicted == targets).sum().item(), targets.size(0)


@METRICS.register("Precision")
def precision(predictions, targets):
    """返回各类别预测正确的数量和预测为该类别的数量。"""
    classes = predictions.size(1)
    predicted = predictions.argmax(dim=1)
    correct = predicted[predicted == targets]
    return torch.bincount(correct, minlength=classes), torch.bincount(predicted, minlength=classes)


@METRICS.register("Recall")
def recall(predictions, targets):
    """返回各类别预测正确的数量和实际属于该类别的数量。"""
    classes = predictions.size(1)
    predicted = predictions.argmax(dim=1)
    correct = predicted[predicted == targets]
    return torch.bincount(correct, minlength=classes), torch.bincount(targets, minlength=classes)


def compute_ratio(correct, total):
    """先累计全数据集计数再相除。按类别统计时取宏平均，分母为零的类别计零。"""
    if torch.is_tensor(total):
        return (correct / total.clamp(min=1)).mean().item()
    return correct / total if total else 0.0

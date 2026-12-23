import torch

from core import METRICS


"""
—————————————————————————————————————————— 分类指标统计 ——————————————————————————————————————————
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


@METRICS.register("WrongConfidence")
def wrong_confidence(predictions, targets):
    """
        只统计分类错误的样本，返回预测置信度之和与错误样本数
    """
    confidence, labels = predictions.float().softmax(dim = 1).max(dim = 1)
    wrong = labels != targets
    return confidence[wrong].sum().item(), wrong.sum().item()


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

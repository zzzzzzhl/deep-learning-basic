import torch


"""
—————————————————————————————————————————— 比值与正负样本计数 ——————————————————————————————————————————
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


"""
—————————————————————————————————————————— 精确率、召回率和 F1 分数 ——————————————————————————————————————————
"""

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


"""
—————————————————————————————————————————— 单个类别的平均精度 ——————————————————————————————————————————
"""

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

    return _compute_ap(scores, correct, target_count)


def _compute_ap(scores, correct, target_count):
    """单类 AP 和多类 mAP 共用已整理好的得分与匹配结果。"""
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

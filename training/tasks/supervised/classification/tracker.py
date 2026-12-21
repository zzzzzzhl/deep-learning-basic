from ...metrics import compute_ratio
from ...base_tracker import BaseTracker


class ClassificationTracker(BaseTracker):
    """
        累计分类指标的分子和分母，所有批次结束后再计算比值
    """

    def __init__(self, metrics):
        super().__init__(metrics)
        self.reset()

    def reset(self):
        self.counts = {}

    def update(self, predictions, targets):
        # 在 CPU 上统计各类别数量，兼容 MPS。
        predictions = predictions.detach().cpu()
        targets = targets.cpu()

        for name, metric in self.metrics.items():
            correct, total = metric(predictions, targets)
            prev_correct, prev_total = self.counts.get(name, (0, 0))
            self.counts[name] = (prev_correct + correct, prev_total + total)

    def compute(self):
        if not self.counts and self.metrics:
            raise ValueError("测试集为空，无法计算指标")

        results = {}
        for name, (correct, total) in self.counts.items():
            results[name] = compute_ratio(correct, total)
        return results

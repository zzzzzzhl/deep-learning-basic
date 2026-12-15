from core import builder, get_defaults
from utils import compute_ratio
from ..base import SupervisedTask


class ClassificationTask(SupervisedTask):
    """复用监督学习训练流程，独立评估时按配置统计分类指标。"""

    def __init__(self, model, criterion, metrics=None, encoder=None):
        super().__init__(model, criterion, encoder=encoder)
        self.metric_configs = get_defaults("experiment")["metrics"] if metrics is None else metrics

    def on_test_start(self):
        self.metrics = builder.build_metrics(self.metric_configs)
        self.counts = {}

    def test_step(self, batch):
        inputs, targets = batch
        # 在 CPU 上统计各类别数量，兼容 MPS。
        predictions = self(inputs).detach().cpu()
        targets = targets.cpu()
        for name, metric in self.metrics.items():
            correct, total = metric(predictions, targets)
            prev_correct, prev_total = self.counts.get(name, (0, 0))
            self.counts[name] = (prev_correct + correct, prev_total + total)

    def on_test_end(self):
        if not self.counts and self.metrics:
            raise ValueError("测试集为空，无法计算指标")
        return {
            name: compute_ratio(correct, total)
            for name, (correct, total) in self.counts.items()
        }

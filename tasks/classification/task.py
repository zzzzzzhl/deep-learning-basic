from ..supervised_task import SupervisedTask
from .tracker import ClassificationTracker


class ClassificationTask(SupervisedTask):
    """复用监督学习训练流程，独立评估时按配置统计分类指标。"""

    def __init__(self, model, criterion, metrics=None, encoder=None):
        super().__init__(model, criterion, encoder=encoder, metrics=metrics)
        self.metric_tracker = ClassificationTracker(self.metrics)

    def on_test_start(self):
        self.metric_tracker.reset()

    def test_step(self, batch):
        inputs, targets = batch
        predictions = self(inputs)
        self.metric_tracker.update(predictions, targets)

    def on_test_end(self):
        return self.metric_tracker.compute()

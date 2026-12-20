from core import TASKS
from ..task import SupervisedTask
from .tracker import ClassificationTracker


@TASKS.register("ClassificationTask")
class ClassificationTask(SupervisedTask):
    """复用监督学习训练流程，独立评估时按配置统计分类指标。"""

    def __init__(self, model, criterion, metrics=None, encoder=None):
        super().__init__(model, criterion, encoder=encoder, metrics=metrics)
        self.metric_tracker = ClassificationTracker(self.metrics)

    @classmethod
    def from_config(cls, config, model):
        """
            分类任务未指定指标时默认计算准确率
        """
        config.setdefault("metrics", [{"type": "Accuracy"}])
        return super().from_config(config, model)

    def on_test_start(self):
        self.metric_tracker.reset()

    def test_step(self, batch):
        inputs, targets = batch
        predictions = self(inputs)
        self.metric_tracker.update(predictions, targets)

    def on_test_end(self):
        return self.metric_tracker.compute()

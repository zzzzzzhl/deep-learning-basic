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

    def get_target_score(self, predictions):
        """
            每个样本取最高类别得分，求和后作为本批次的求导目标
        """
        return predictions.amax(dim = -1).sum()

    def reset_metrics(self):
        self.metric_tracker.reset()

    def compute_metrics(self):
        return self.metric_tracker.compute()

    def validation_step(self, batch):
        _, targets = self.unpack_batch(batch)
        loss, predictions = self._shared_step(batch)
        self.metric_tracker.update(predictions, targets)
        return loss

    def on_test_start(self):
        self.reset_metrics()

    def test_step(self, batch):
        _, targets = self.unpack_batch(batch)
        predictions = self.forward_batch(batch)
        self.record_batch(batch, predictions)
        self.metric_tracker.update(predictions, targets)

    def on_test_end(self):
        return self.compute_metrics()

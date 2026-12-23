from core import TASKS
from ..task import SupervisedTask
from .tracker import ClassificationTracker


@TASKS.register("ClassificationTask")
class ClassificationTask(SupervisedTask):
    """复用监督学习训练流程，独立评估时按配置统计分类指标。"""

    default_config = {
        "metrics": [{"type": "Accuracy"}]
    }

    def __init__(self, model, criterion, metrics = None, encoder = None, val_criterion = None):
        super().__init__(
            model, criterion, encoder = encoder, metrics = metrics, val_criterion = val_criterion
        )
        self.metric_tracker = ClassificationTracker(self.metrics)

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

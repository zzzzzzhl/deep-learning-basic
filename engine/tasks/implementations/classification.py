from utils.metrics import accuracy
from ..base import SupervisedTask


class ClassificationTask(SupervisedTask):
    """沿用监督学习的训练流程，测试时统计分类准确率。"""

    def on_test_start(self):
        self.correct = 0
        self.total = 0

    def test_step(self, batch):
        inputs, targets = batch
        predictions = self(inputs)
        correct, total = accuracy(predictions, targets)
        self.correct += correct
        self.total += total

    def on_test_end(self):
        if self.total == 0:
            raise ValueError("测试集为空，无法计算准确率")
        return {"accuracy": self.correct / self.total}

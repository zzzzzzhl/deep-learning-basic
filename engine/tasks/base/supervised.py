from .task import BaseTask


class SupervisedTask(BaseTask):
    """复用输入和目标成对出现的监督学习流程。"""

    def __init__(self, model, criterion):
        super().__init__()
        self.model = model
        self.criterion = criterion

    def forward(self, x):
        return self.model(x)

    def _shared_step(self, batch):
        inputs, targets = batch
        predictions = self(inputs)
        return self.criterion(predictions, targets)

    def training_step(self, batch):
        return self._shared_step(batch)

    def validation_step(self, batch):
        return self._shared_step(batch)

from core import TASKS, builder
from ..base_task import BaseTask


@TASKS.register("SupervisedTask")
class SupervisedTask(BaseTask):
    """复用输入和目标成对出现的监督学习流程。"""

    def __init__(self, model, criterion, encoder=None, metrics=None):
        super().__init__()
        self.model = model
        self.criterion = criterion
        self.encoder = encoder
        self.metrics = metrics or {}

    @classmethod
    def from_config(cls, config, model, **kwargs):
        """
            复用已构建的模型，为监督任务配置损失函数和指标
        """
        criterion = builder.build_loss(config["loss"])
        metrics = builder.build_metrics(config.get("metrics") or [])

        return cls(model, criterion, metrics = metrics, **kwargs)

    def forward(self, x):
        return self.model(x)

    def _shared_step(self, batch):
        inputs, targets = batch

        if self.encoder is not None:
            image_size = inputs.shape[-2:]
            targets = self.encoder(targets, image_size)

        predictions = self(inputs)
        loss = self.criterion(predictions, targets)

        return loss, predictions

    def training_step(self, batch):
        loss, _ = self._shared_step(batch)
        return loss

    def validation_step(self, batch):
        loss, _ = self._shared_step(batch)
        return loss

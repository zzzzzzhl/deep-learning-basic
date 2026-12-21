import torch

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

    def unpack_batch(self, batch):
        """
            默认第一项为主输入，最后一项为标签，其他数据格式可重写此方法
        """
        return batch[0], batch[-1]

    def forward_batch(self, batch):
        """
            监督任务从批次中取出输入，训练、验证、评测和钩子共用前向逻辑
        """
        inputs, _ = self.unpack_batch(batch)
        if not self.training and torch.is_grad_enabled():
            # 分析冻结层时，让浮点输入参与求导，保留原始批次
            if torch.is_tensor(inputs) and inputs.is_floating_point() and not inputs.requires_grad:
                inputs = inputs.detach().requires_grad_(True)
        return self(inputs)

    def visualization_batch(self, batch):
        return self.unpack_batch(batch)

    def training_step(self, batch):
        loss, _ = self._shared_step(batch)
        return loss

    def validation_step(self, batch):
        loss, _ = self._shared_step(batch)
        return loss

    def _shared_step(self, batch):
        predictions = self.forward_batch(batch)
        loss = self._compute_loss(predictions, batch)
        self.record_batch(batch, predictions, loss)
        return loss, predictions

    def _compute_loss(self, predictions, batch):
        """
            训练、验证和钩子采集共用标签编码与损失计算
        """
        inputs, targets = self.unpack_batch(batch)
        if self.encoder is not None:
            image_size = inputs.shape[-2:]
            targets = self.encoder(targets, image_size)
        return self.criterion(predictions, targets)

    def _hook_targets(self, batch, predictions, names, losses):
        """
            只分析预测得分时跳过损失计算，多个子损失共用一次计算结果
        """
        loss_names = [name for name in names if name != "score"]
        results = {}
        if loss_names:
            results = super()._hook_targets(batch, predictions, loss_names, losses)
        if "score" in names:
            results["score"] = self.get_target_score(predictions)
        return results

    def get_target_score(self, predictions):
        raise NotImplementedError("当前任务未定义预测得分")

import torch
from ..trackers import LossTracker
from .base_runner import BaseRunner


class TrainRunner(BaseRunner):
    """
        从数据管理器获取训练和验证加载器，按轮次执行训练、验证和样本推理
    """

    def __init__(self,
                 task,
                 optimizer,
                 data_manager,
                 scheduler = None,
                 *, device,
                 config = None,
                 callback_manager = None):

        super().__init__(task, device, data_manager, callback_manager = callback_manager)
        self.config = config
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.loss_tracker = LossTracker()
        self.val_loss = None
        self.val_metrics = {}
        self.epoch = 0
        self.best_val_loss = float("inf")
        self.val_epoch = 0

    @property
    def has_validation_results(self):
        return self.val_epoch == self.epoch and self.val_loss is not None

    def train_one_epoch(self):
        """
            训练一个epoch
        """
        self.task.train()
        self.loss_tracker.reset()

        for index, batch in enumerate(self.data_manager.get("train")):
            with self._batch_context(index, batch):
                self.optimizer.zero_grad()
                result = self.task.training_step(self.batch)

                # 累计各项损失，只用主损失反向传播
                losses = self.loss_tracker.update(result)
                loss = losses["loss"]
                loss.backward()
                self.optimizer.step()

        self.train_losses = self.loss_tracker.compute()
        return self.train_losses["loss"]

    @torch.no_grad()
    def validate(self):
        """
            验证模型
        """
        val_loader = self.data_manager.loaders.get("val")
        if val_loader is None:
            return None

        self.task.eval()
        self.task.reset_metrics()
        self.loss_tracker.reset()

        for batch in val_loader:
            batch = self._move_batch(batch)

            result = self.task.validation_step(batch)
            self.loss_tracker.update(result)

        self.val_losses = self.loss_tracker.compute()
        self.val_metrics = self.task.compute_metrics()
        return self.val_losses["loss"]

    @torch.inference_mode()
    def _run_fixed_samples(self):
        """
            使用更新后的权重对选中的固定样本推理，不参与损失和指标统计
        """
        for inputs, samples in self.sample_plan.fixed_batches():
            with self.task.evaluation_mode(), self._sample_context(samples):
                self.task.inference_step(self._move_batch(inputs))

    def fit(self, epochs, val_interval):
        """
            完整的训练过程，参数epoch个数，多少epoch验证一次
        """
        train_loader = self.data_manager.get("train")
        val_loader = self.data_manager.loaders.get("val")
        with self._session("train", train_loader, val_loader):
            self.callback_manager.call("on_train_begin", self)

            for epoch in range(self.epoch + 1, epochs + 1):
                self.epoch = epoch
                self.sample_plan.reset(epoch, epochs)

                self.callback_manager.call("on_epoch_begin", self)

                self.train_loss = self.train_one_epoch()

                if val_interval > 0 and epoch % val_interval == 0:
                    self.val_loss = self.validate()
                    self.val_epoch = epoch

                if self.scheduler is not None:
                    self.scheduler.step()

                self._run_fixed_samples()
                self._end("on_epoch_end")

            self._end("on_train_end")

    def load_checkpoint(self, path):
        """
            恢复任务和训练状态，从已完成轮次的下一轮继续训练
        """
        checkpoint = self.task.load_checkpoint(path)
        self.restore_training_state(checkpoint)

    def restore_training_state(self, checkpoint):
        """
            从已读取的断点恢复训练进度
        """
        self.optimizer.load_state_dict(checkpoint["optimizer"])

        if self.scheduler is not None and checkpoint["scheduler"] is not None:
            self.scheduler.load_state_dict(checkpoint["scheduler"])

        self.epoch = checkpoint["epoch"]
        self.best_val_loss = checkpoint["best_val_loss"]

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
        self.epoch = 0
        self.best_val_loss = float("inf")

    def fit(self, epochs, val_interval):
        """
            完整的训练过程，参数epoch个数，多少epoch验证一次
        """
        train_loader = self.data_manager.get("train")
        val_loader = self.data_manager.loaders.get("val")
        self.data_store.clear("history")
        with self._session("train", train_loader, val_loader):
            self.callback_manager.call("on_train_begin", self)

            for epoch in range(self.epoch + 1, epochs + 1):
                with self.data_store.lifetime("epoch"):
                    self._run_epoch(epoch, epochs, val_interval)

            self._end("on_train_end")

    def _run_epoch(self, epoch, epochs, val_interval):
        self.epoch = epoch
        self.sample_plan.reset(epoch, epochs)
        self.callback_manager.call("on_epoch_begin", self)

        # 记录本轮实际使用的学习率，调度器在本轮结束后更新
        rates = {}
        for index, group in enumerate(self.optimizer.param_groups, start = 1):
            name = "lr" if len(self.optimizer.param_groups) == 1 else f"lr_{index}"
            rates[name] = float(group["lr"])
        self._record_epoch("learning_rates", rates)

        self._record_epoch("train_losses", self.train_one_epoch())

        if val_interval > 0 and epoch % val_interval == 0:
            self.validate()

        if self.scheduler is not None:
            self.scheduler.step()

        self._run_fixed_samples()
        self._end("on_epoch_end")

    def _record_epoch(self, name, values):
        self.data_store.set(name, values, scope = "epoch")
        self.data_store.append(name, values, step = self.epoch)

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
                losses = self.task.record_losses(result)
                self.loss_tracker.update(losses)
                losses["loss"].backward()
                self.optimizer.step()

        return self.loss_tracker.compute()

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

            with self.data_store.lifetime("batch"):
                result = self.task.validation_step(batch)
                losses = self.task.record_losses(result)
                self.loss_tracker.update(losses)

        self._record_epoch("val_losses", self.loss_tracker.compute())
        metrics = self.task.compute_metrics()
        if metrics:
            self._record_epoch("metrics", metrics)

    def _run_fixed_samples(self):
        """
            按本轮的采样计划执行钩子，不参与训练和验证统计
        """
        for batch, samples in self.sample_plan.fixed_batches():
            with self.data_store.lifetime("batch"), self._sample_callbacks(samples):
                self.task.hook_step(self._move_batch(batch), samples, self.epoch)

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

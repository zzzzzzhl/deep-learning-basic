import torch

from core import Config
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
                 monitor = None):

        super().__init__(task, device, data_manager, monitor = monitor)
        self.config = config
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.epoch = 0
        self.best_val_loss = float("inf")

    @classmethod
    def build(cls, config, **kwargs):
        """
            训练轮数默认一轮，val_interval 为 0 时不验证
        """
        defaults = {
            "epochs": 1,
            "val_interval": 0,
            "resume_path": None
        }
        config["trainer"] = Config.merge_config(defaults, config.get("trainer") or {})
        return cls(config = config, **kwargs)

    def fit(self, epochs = None, val_interval = None):
        """
            使用本次训练配置，直接传入的轮数和验证间隔优先
        """
        if epochs is None:
            epochs = self.config["trainer"]["epochs"]
        if val_interval is None:
            val_interval = self.config["trainer"]["val_interval"]

        train_loader = self.data_manager.get("train")
        val_loader = self.data_manager.loaders.get("val")
        with self.monitor.session(self, "train", train_loader, val_loader):
            self.monitor.emit("on_train_begin", self)

            for epoch in range(self.epoch + 1, epochs + 1):
                self.epoch = epoch
                with self.monitor.epoch(self, epochs):
                    self._run_epoch(val_interval)

            self.monitor.emit("on_train_end", self)

    def _run_epoch(self, val_interval):
        # 记录本轮实际使用的学习率，调度器在本轮结束后更新
        rates = {}
        for index, group in enumerate(self.optimizer.param_groups, start = 1):
            name = "lr" if len(self.optimizer.param_groups) == 1 else f"lr_{index}"
            rates[name] = float(group["lr"])

        self.train_one_epoch()
        results = {"learning_rates": rates}
        if val_interval > 0 and self.epoch % val_interval == 0:
            results.update(self.validate())

        if self.scheduler is not None:
            self.scheduler.step()

        self.monitor.emit("on_epoch_end", self, **results)

    def train_one_epoch(self):
        """
            训练一个epoch
        """
        self.task.train()

        for index, batch in enumerate(self.data_manager.get("train")):
            with self._batch_context(index, batch):
                self.optimizer.zero_grad()
                result = self.task.training_step(self.batch)
                loss = self._report_loss(result, self.batch)
                loss.backward()
                self.optimizer.step()

    @torch.no_grad()
    def validate(self):
        """
            验证模型
        """
        val_loader = self.data_manager.loaders.get("val")
        if val_loader is None:
            return {}

        self.task.eval()
        self.task.reset_metrics()

        for index, batch in enumerate(val_loader):
            with self.monitor.validation_batch(self, batch, index):
                batch = self._move_batch(batch)
                result = self.task.validation_step(batch)
                self._report_loss(result, batch)

        results = {}
        metrics = self.task.compute_metrics()
        if metrics:
            results["metrics"] = metrics
        return results

    def _report_loss(self, result, batch):
        """
            只上报训练和验证产生的损失，主损失保留计算图用于反向传播
        """
        losses = self.task.loss_dict(result)
        self.monitor.emit("on_loss", self, losses = losses, batch_size = self.task.get_batch_size(batch))
        return losses["loss"]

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

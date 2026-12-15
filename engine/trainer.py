import torch

from core import builder, get_defaults
import callbacks  # 注册内置回调
from utils import get_device, move_to_device

_defaults = get_defaults("experiment")


class BaseTrainer:
    """
        训练类的基类，希望传入的参数
        模型
        优化器
        训练数据集
        验证数据集，
        调度器
        训练设备
        保存权重等回调
    """

    def __init__(self, 
                 task, 
                 optimizer,
                 train_loader, 
                 val_loader = None,
                 scheduler = None, 
                 device = _defaults["trainer"]["device"],
                 callbacks = None):

        self.device = get_device(device)
        self.task = task.to(self.device)
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.val_loss = None
        self.epoch = 0
        self.best_val_loss = float("inf")
        self.val_epoch = 0

        if callbacks is None:
            callbacks = builder.build_callbacks(_defaults["callbacks"])
        self.callbacks = callbacks

    def _call_callbacks(self, event):
        """
            触发回调
        """
        for callback in self.callbacks:
            func = getattr(callback, event)
            func(self)

    def train_one_epoch(self):
        """
            训练一个epoch
        """
        self.task.train()
        total_loss = 0

        for batch in self.train_loader:
            self._call_callbacks("on_batch_begin")

            self.optimizer.zero_grad()

            batch = move_to_device(batch, self.device)
            loss = self.task.training_step(batch)

            loss.backward()
            self.optimizer.step()

            self.batch_loss = loss.item()
            total_loss += self.batch_loss

            self._call_callbacks("on_batch_end")

        self.train_loss = total_loss / len(self.train_loader)
        return self.train_loss    

    @torch.no_grad()
    def validate(self):
        """
            验证模型
        """
        if self.val_loader is None:
            return None

        self.task.eval()
        total_loss = 0

        for batch in self.val_loader:
            batch = move_to_device(batch, self.device)
            loss = self.task.validation_step(batch)
            total_loss += loss.item()

        self.val_loss = total_loss / len(self.val_loader)
        return self.val_loss

    def fit(self, epochs, val_interval=_defaults["trainer"]["val_interval"]):
        """
            完整的训练过程，参数epoch个数，多少epoch验证一次
        """
        self._call_callbacks("on_train_begin")

        for epoch in range(self.epoch + 1, epochs + 1):
            self.epoch = epoch

            self._call_callbacks("on_epoch_begin")

            self.train_loss = self.train_one_epoch()

            if val_interval > 0 and epoch % val_interval == 0:
                self.val_loss = self.validate()
                self.val_epoch = epoch

            if self.scheduler is not None:
                self.scheduler.step()

            self._call_callbacks("on_epoch_end")

        self._call_callbacks("on_train_end")

    def load_checkpoint(self, path):
        """
            从断点加载模型并继续训练, 输入保存的目录，保存代码在/callbacks中checkpoint中
        """
        checkpoint = torch.load(path, map_location = "cpu", weights_only = True)

        self.task.load_state_dict(checkpoint["task"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])

        if self.scheduler is not None and checkpoint["scheduler"] is not None:
            self.scheduler.load_state_dict(checkpoint["scheduler"])

        self.epoch = checkpoint["epoch"]

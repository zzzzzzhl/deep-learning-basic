from pathlib import Path
from time import perf_counter

import torch

from core import BaseManager, CALLBACKS
from ..renderer import Renderer
from .factory import build_callbacks
from .logger import get_logger, log_run_config


"""
—————————————————————————————————————————— 回调基类 ——————————————————————————————————————————
"""

class Callback:
    """
        训练和评测共用的回调基类，子类按需重写对应事件。
    """


"""
—————————————————————————————————————————— 回调管理 ——————————————————————————————————————————
"""

class CallbackManager(BaseManager):
    """
        按名称管理当前阶段的回调，执行监控管理器指定的方法
    """

    config_key = "callbacks"

    def __init__(self, callbacks = None):
        super().__init__()
        if callbacks is not None:
            self.callbacks = callbacks

    @classmethod
    def build(cls, config):
        manager = cls()
        manager.config = config
        return manager

    def prepare(self, stage, *, directory = None):
        """
            进入阶段时只创建本阶段的回调
        """
        self.callbacks = build_callbacks(self.config[stage], directory = directory)

    @property
    def callbacks(self):
        return list(self.items.values())

    @callbacks.setter
    def callbacks(self, callbacks):
        self.clear()
        if isinstance(callbacks, dict):
            for name, callback in callbacks.items():
                self.register(name, callback)
        else:
            for callback in callbacks:
                self.register(callback)

    def register(self, name, callback = None):
        """
            只传入回调时使用类名，同类回调按注册顺序追加编号
        """
        if callback is None:
            callback = name
            name = type(callback).__name__
            index = 2
            while name in self.items:
                name = f"{type(callback).__name__}_{index}"
                index += 1

        return super().register(name, callback)

    def call(self, name, func, *args, **kwargs):
        """
            调用指定回调的方法
        """
        callback = self.get(name)
        return getattr(callback, func)(*args, **kwargs)


"""
—————————————————————————————————————————— 损失采集回调 ——————————————————————————————————————————
"""

@CALLBACKS.register("loss")
class LossCallback(Callback):
    """
        分别统计训练和验证的各项损失，按实际样本数加权
    """

    supported_stage = "train"

    def __init__(self):
        from engine.trackers import LossTracker

        self.train = LossTracker()
        self.val = LossTracker()

    def on_epoch_begin(self, trainer):
        self.train.reset()
        self.val.reset()

    def on_loss(self, trainer):
        tracker = self.train if trainer.task.training else self.val
        losses = trainer.monitor.get_data("losses")
        batch_size = trainer.monitor.get_data("batch_size")
        tracker.update(losses, batch_size)

    def on_epoch_collect(self, trainer):
        results = {}
        if self.train.num_samples:
            results["train_losses"] = self.train.compute()
        if self.val.num_samples:
            results["val_losses"] = self.val.compute()
        return results


"""
—————————————————————————————————————————— 日志回调 ——————————————————————————————————————————
"""

@CALLBACKS.register("logger")
class LoggerCallback(Callback):
    """
        按阶段记录训练进度、评测权重和指标
    """

    def __init__(self, log_file):
        self.log_file = log_file

    def on_train_begin(self, trainer):
        self.logger = get_logger("train", self.log_file)
        self.start_time = perf_counter()
        self.logger.info("开始训练")
        if trainer.epoch > 0:
            self.logger.info(f"已恢复第 {trainer.epoch} 轮断点，从第 {trainer.epoch + 1} 轮继续训练")
        log_run_config(self.logger, trainer.config, trainer.device)

    def on_epoch_end(self, trainer):
        monitor = trainer.monitor
        train = monitor.get_data("train_losses", "epoch")
        val = monitor.get_data("val_losses", "epoch")
        message = f"Epoch {trainer.epoch}"
        if train:
            message += f" Train Loss: {train['loss']:.4f}"
        if val:
            message += f" Val Loss: {val['loss']:.4f}"
        for name, value in monitor.get_data("metrics", "epoch", {}).items():
            message += f" {name}: {value:.4f}"

        self.logger.info(message)

    def on_train_end(self, trainer):
        elapsed = int(perf_counter() - self.start_time)
        hours, remainder = divmod(elapsed, 3600)
        minutes, seconds = divmod(remainder, 60)
        self.logger.info(f"训练结束，总耗时 {hours}小时{minutes}分{seconds}秒")

    def on_test_begin(self, evaluator):
        self.logger = get_logger("evaluate", self.log_file)
        self.logger.info("开始评测")
        if evaluator.checkpoint_path is None:
            self.logger.info("使用当前模型权重评测")
        log_run_config(self.logger, evaluator.config, evaluator.device, evaluator.checkpoint_path)

    def on_test_end(self, evaluator):
        for name, value in evaluator.monitor.get_data("test_metrics", "history").items():
            self.logger.info(f"{name}: {value:.4f}")


"""
—————————————————————————————————————————— 权重保存回调 ——————————————————————————————————————————
"""

@CALLBACKS.register("checkpoint")
class SaveCheckpointCallback(Callback):
    """
        将当前训练状态保存到指定目录
    """

    supported_stage = "train"
    default_config = {"save_dir": "outputs/checkpoints"}

    def __init__(self, save_dir):
        self.save_dir = Path(save_dir)

    def save_best(self, trainer):
        self.save(trainer, "best.pt")

    def save_epoch(self, trainer):
        self.save(trainer, f"epoch_{trainer.epoch}.pt")

    def save_last(self, trainer):
        self.save(trainer, "last.pt")

    def save(self, trainer, filename):
        self.save_dir.mkdir(parents=True, exist_ok=True)
        checkpoint = {
            "epoch": trainer.epoch,
            "best_val_loss": trainer.best_val_loss,
            "task": trainer.task.state_dict(),
            "optimizer": trainer.optimizer.state_dict(),
            "scheduler": (
                trainer.scheduler.state_dict()
                if trainer.scheduler is not None else None
            )
        }

        # 只保存归一化参数，独立评测时无需再次读取训练集
        data = (trainer.config or {}).get("data", {})
        if data.get("normalize") is not None:
            checkpoint["normalize"] = data["normalize"]

        torch.save(checkpoint, self.save_dir / filename)


"""
—————————————————————————————————————————— 可视化回调 ——————————————————————————————————————————
"""

@CALLBACKS.register("visualization")
class VisualizationCallback(Callback):
    """
        接收本次绘图的数据，按样本所属轮次保存
    """

    def __init__(self, renderer, save_dir, params):
        self.renderer = renderer
        self.save_dir = Path(save_dir)
        self.params = params
        self.paths = None
        self.epoch = None

    def output_paths(self):
        """仅被组合图引用时记录路径，同一轮的多个样本按索引区分。"""
        if self.paths is None:
            self.paths = {}
        return self.paths

    def render(self, data, context, epoch = None):
        params = {**context, **self.params}
        directory = self.save_dir
        if epoch is not None:
            directory = directory / f"epoch_{epoch}"
        params["save_dir"] = directory
        paths = Renderer.draw(self.renderer, data, params)
        if self.paths is not None and paths:
            if epoch != self.epoch:
                self.paths.clear()
                self.epoch = epoch
            self.paths[data.get("index")] = paths

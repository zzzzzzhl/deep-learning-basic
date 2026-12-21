from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

import torch

from core import BaseManager, CALLBACKS
from .logger import get_logger, log_run_config


"""
—————————————————————————————————————————— 回调基类 ——————————————————————————————————————————
"""

class Callback:
    """
        训练和评测共用的回调基类，子类按需重写对应事件。
    """

    def on_train_begin(self, trainer):
        pass

    def on_train_end(self, trainer):
        pass

    def on_epoch_begin(self, trainer):
        pass

    def on_epoch_end(self, trainer):
        pass

    def on_test_begin(self, evaluator):
        pass

    def on_test_end(self, evaluator):
        pass

    def on_batch_begin(self, runner):
        pass

    def on_batch_end(self, runner):
        pass

    def on_sample_begin(self, runner):
        pass

    def on_sample_end(self, runner):
        pass

    def on_cleanup(self, runner):
        pass


"""
—————————————————————————————————————————— 回调管理 ——————————————————————————————————————————
"""

class CallbackManager(BaseManager):
    """
        管理一个运行阶段的回调，按注册顺序分发事件
    """

    def __init__(self, callbacks = None):
        super().__init__()
        if callbacks is not None:
            self.callbacks = callbacks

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

    def call(self, event, runner):
        """
            同一个事件可以触发多个回调
        """
        for callback in self.callbacks:
            func = getattr(callback, event, None)
            if func is not None:
                func(runner)

    @contextmanager
    def session(self, runner):
        """
            运行结束或中途异常时通知回调释放资源
        """
        try:
            yield
        finally:
            self.call("on_cleanup", runner)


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
        store = trainer.data_store
        train = store.get("train_losses", "epoch")
        val = store.get("val_losses", "epoch")
        message = f"Epoch {trainer.epoch} Train Loss: {train['loss']:.4f}"

        if val:
            message += f" Val Loss: {val['loss']:.4f}"
            for name, value in store.get("metrics", "epoch", {}).items():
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
        for name, value in evaluator.data_store.get("test_metrics", "history").items():
            self.logger.info(f"{name}: {value:.4f}")


"""
—————————————————————————————————————————— 权重保存回调 ——————————————————————————————————————————
"""

@CALLBACKS.register("checkpoint")
class SaveCheckpointCallback(Callback):
    """
        检查点保存回调，输入保存地址以及对应的保存间隔
        保存目录
        保存间隔（epoch）
        是否保存最好的
        是否保存最新的
    """

    supported_stage = "train"

    default_config = {
        "save_dir": "outputs/checkpoints",
        "interval": 0,
        "save_best": False,
        "save_last": True
    }

    def __init__(self, save_dir, interval, save_best, save_last):
        self.save_dir = Path(save_dir)
        self.interval = interval
        self.save_best = save_best
        self.save_last = save_last

    def on_epoch_end(self, trainer):
        val = trainer.data_store.get("val_losses", "epoch")
        if self.save_best and val and val["loss"] < trainer.best_val_loss:
            trainer.best_val_loss = val["loss"]
            self.save(trainer, "best.pt")

        if self.interval > 0 and trainer.epoch % self.interval == 0:
            self.save(trainer, f"epoch_{trainer.epoch}.pt")

    def on_train_end(self, trainer):
        if self.save_last:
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
        只在指定事件读取数据并绘图，数据的产生和释放由外部负责
    """

    def __init__(self, renderers):
        self.renderers = renderers

    def on_batch_end(self, runner):
        self._draw(runner, "on_batch_end")

    def on_epoch_end(self, trainer):
        self._draw(trainer, "on_epoch_end")

    def on_train_end(self, trainer):
        self._draw(trainer, "on_train_end")

    def on_test_end(self, evaluator):
        self._draw(evaluator, "on_test_end")

    def _draw(self, runner, event):
        store = runner.data_store
        for name, config in self.renderers.items():
            if config["event"] != event:
                continue

            if config["per_sample"]:
                for record in store.pending(name, config["scope"], event):
                    self._draw_sample(config, record)
            elif event != "on_epoch_end" or runner.epoch % config["interval"] == 0:
                data = {}
                for key in config["requires"]:
                    data[key] = store.get(key, "history", {})
                path = Path(config["save_dir"]) / config["filename"]
                config["renderer"](**data, save_path = path)

    def _draw_sample(self, config, record):
        directory = Path(config["save_dir"])
        filename = config["filename"].format(index = record["index"])
        if config["stage"] == "train":
            directory = directory / f"epoch_{record['epoch']}"

        data = {}
        for key in config["requires"]:
            data[key] = record["data"][key]
        config["renderer"](**data, save_path = directory / filename)

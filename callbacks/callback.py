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
        message = f"Epoch {trainer.epoch}"
        message += f" Train Loss: {trainer.train_loss:.4f}"

        if trainer.has_validation_results:
            message += f" Val Loss: {trainer.val_loss:.4f}"

            for name, value in trainer.val_metrics.items():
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
        for name, value in evaluator.results.items():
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
        if self.save_best and trainer.has_validation_results and trainer.val_loss < trainer.best_val_loss:
            trainer.best_val_loss = trainer.val_loss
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
        按配置绘制训练曲线和检测结果
    """

    def __init__(self, renderers):
        self.curves = {}
        self.sample_configs = {}
        self.pending = {}

        for name, config in renderers.items():
            if config["type"] == "curve":
                if config["stage"] != "train" or config["event"] not in ("on_epoch_end", "on_train_end"):
                    raise ValueError("训练曲线仅支持 on_epoch_end 或 on_train_end")
                self.curves[name] = config
            elif config["type"] == "detection":
                self.sample_configs[name] = config

    def on_train_begin(self, trainer):
        self.train_history = {}
        self.val_history = {}
        self.metric_history = {}
        self.lr_history = {}

    def on_epoch_begin(self, trainer):
        """
            调度器在每轮结束时更新学习率，提前记录本轮各参数组实际使用的值
        """
        if not self.curves:
            return

        groups = trainer.optimizer.param_groups
        rates = {}
        for index, group in enumerate(groups, start = 1):
            name = "lr" if len(groups) == 1 else f"lr_{index}"
            rates[name] = float(group["lr"])
        self._record_history(self.lr_history, trainer.epoch, rates)

    def on_sample_begin(self, runner):
        """
            只对需要绘制检测结果的样本保留预测值
        """
        positions = set()
        for name in self.sample_configs:
            positions.update(runner.samples.get(name, ()))
        if positions:
            runner.task.prepare_outputs(positions)

    def on_sample_end(self, runner):
        for name, config in self.sample_configs.items():
            if name not in runner.samples:
                continue
            directory = Path(config["save_dir"])
            if config["stage"] == "train":
                directory = directory / f"epoch_{runner.epoch}"

            for position, sample in runner.samples[name].items():
                index, image, target = sample
                prediction = runner.task.get_prediction(position)
                path = directory / f"image_{index:06d}.png"
                self.pending.setdefault(name, []).append((image, target, prediction, path))

    def on_batch_end(self, runner):
        self._draw_samples("on_batch_end")

    def on_epoch_end(self, trainer):
        if self.curves:
            self._record_history(self.train_history, trainer.epoch, trainer.train_losses)
            if trainer.has_validation_results:
                self._record_history(self.val_history, trainer.epoch, trainer.val_losses)
                self._record_history(self.metric_history, trainer.epoch, trainer.val_metrics)
            self._draw_curves("on_epoch_end")
        self._draw_samples("on_epoch_end")

    def on_train_end(self, trainer):
        self._draw_curves("on_train_end")
        self._draw_samples("on_train_end")

    def on_test_end(self, evaluator):
        self._draw_samples("on_test_end")

    def on_cleanup(self, runner):
        self.pending.clear()

    def _draw_samples(self, event):
        for name, items in self.pending.items():
            config = self.sample_configs[name]
            if config["event"] != event:
                continue
            for image, target, prediction, path in items:
                config["renderer"](image, target, prediction, save_path = path)
            items.clear()

    def _draw_curves(self, event):
        for config in self.curves.values():
            if config["event"] != event or not self.train_history:
                continue

            rows = {}
            rows["Training"] = self._group_curves(self.train_history)
            rows["Training"]["Learning rate"] = self.lr_history
            if self.val_history:
                rows["Validation"] = self._group_curves(self.val_history)
                if self.metric_history:
                    rows["Validation"]["Metrics"] = self.metric_history

            save_path = Path(config["save_dir"]) / "history.png"
            config["renderer"](rows, save_path = save_path)

    def _record_history(self, history, epoch, values):
        """
            按实际轮次记录损失、学习率或指标
        """
        for name, value in values.items():
            history.setdefault(name, {})[epoch] = value

    def _group_curves(self, history):
        """
            总损失和各项子损失分开绘制，避免数值较小的曲线挤在一起
        """
        groups = {}
        components = {}
        for name, values in history.items():
            if name == "loss":
                groups["Total loss"] = {name: values}
            else:
                components[name] = values

        if components:
            groups["Loss components"] = components
        return groups

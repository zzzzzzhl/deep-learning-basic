from pathlib import Path
from time import perf_counter

from core import CALLBACKS, Callback
from utils import get_logger, plot_curve_grid
from utils.logger import log_run_config

@CALLBACKS.register("logger")
class LoggerCallback(Callback):
    """
        日志回调通用实现，开始结束和epoch结束都会打印
    """

    def __init__(self, log_file, plot):
        self.logger = get_logger(log_file = log_file)
        self.plot = plot
        self.plot_dir = Path(log_file).parent / "curves"

    def on_train_begin(self, trainer):
        self.train_history = {}
        self.val_history = {}
        self.metric_history = {}
        self.start_time = perf_counter()
        self.logger.info("开始训练")
        log_run_config(self.logger, trainer.config, trainer.device)

    def on_epoch_end(self, trainer):
        message = f"Epoch {trainer.epoch}"
        message += f" Train Loss: {trainer.train_loss:.4f}"

        self._record_history(self.train_history, trainer.epoch, trainer.train_losses)

        if trainer.val_epoch == trainer.epoch and trainer.val_loss is not None:
            message += f" Val Loss: {trainer.val_loss:.4f}"
            self._record_history(self.val_history, trainer.epoch, trainer.val_losses)
            self._record_history(self.metric_history, trainer.epoch, trainer.val_metrics)

            for name, value in trainer.val_metrics.items():
                message += f" {name}: {value:.4f}"

        self.logger.info(message)

    def on_train_end(self, trainer):
        elapsed = int(perf_counter() - self.start_time)
        hours, remainder = divmod(elapsed, 3600)
        minutes, seconds = divmod(remainder, 60)
        self.logger.info(f"训练结束，总耗时 {hours}小时{minutes}分{seconds}秒")
        if self.plot and self.train_history:
            rows = {}
            rows["Training"] = self._group_curves(self.train_history)
            if self.val_history:
                rows["Validation"] = self._group_curves(self.val_history)
                if self.metric_history:
                    rows["Validation"]["Metrics"] = self.metric_history

            save_path = self.plot_dir / "history.png"
            plot_curve_grid(rows, save_path)
            self.logger.info(f"训练曲线已保存到 {save_path}")

    def _record_history(self, history, epoch, values):
        """
            按实际轮次记录各项损失或指标
        """
        for name, value in values.items():
            if name not in history:
                history[name] = {}

            history[name][epoch] = value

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

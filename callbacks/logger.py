from time import perf_counter

from core.callback import Callback
from core.register import CALLBACKS
from utils.logger import get_logger

"""
    日志回调通用实现，开始结束和epoch结束都会打印
"""
@CALLBACKS.register("logger")
class LoggerCallback(Callback):
    def __init__(self, log_file=None):
        self.logger = get_logger(log_file=log_file)

    def on_train_begin(self, trainer):
        self.start_time = perf_counter()
        self.logger.info("开始训练")

    def on_epoch_end(self, trainer):
        message = f"Epoch {trainer.epoch}"
        message += f" Train Loss: {trainer.train_loss:.4f}"

        if trainer.val_loss is not None:
            message += f" Last Val Loss: {trainer.val_loss:.4f}"

        self.logger.info(message)

    def on_train_end(self, trainer):
        elapsed = int(perf_counter() - self.start_time)
        hours, remainder = divmod(elapsed, 3600)
        minutes, seconds = divmod(remainder, 60)
        self.logger.info(f"训练结束，总耗时 {hours}小时{minutes}分{seconds}秒")

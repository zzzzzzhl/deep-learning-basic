import torch
from pathlib import Path
from core import CALLBACKS, Callback, get_defaults

_defaults = get_defaults("callbacks", "checkpoint")

@CALLBACKS.register("checkpoint")
class CheckpointCallback(Callback):
    """
        检查点保存回调，输入保存地址以及对应的保存间隔
        保存目录
        保存间隔（epoch）
        是否保存最好的
        是否保存最新的
    """

    def __init__(self, save_dir=_defaults["save_dir"], interval=_defaults["interval"],
                 save_best=_defaults["save_best"], save_last=_defaults["save_last"]):
        self.save_dir = Path(save_dir)
        self.interval = interval
        self.save_best = save_best
        self.save_last = save_last

    def on_epoch_end(self, trainer):
        if self.save_best and trainer.val_epoch == trainer.epoch:
            if trainer.val_loss is not None and trainer.val_loss < trainer.best_val_loss:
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
            "task": trainer.task.state_dict(),
            "optimizer": trainer.optimizer.state_dict(),
            "scheduler": (
                trainer.scheduler.state_dict()
                if trainer.scheduler is not None else None
            )
        }

        torch.save(checkpoint, self.save_dir / filename)

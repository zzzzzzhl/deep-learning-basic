from torch.optim import lr_scheduler

from core.register import SCHEDULERS


SCHEDULERS.register("StepLR")(lr_scheduler.StepLR)
SCHEDULERS.register("CosineAnnealingLR")(lr_scheduler.CosineAnnealingLR)
SCHEDULERS.register("ExponentialLR")(lr_scheduler.ExponentialLR)

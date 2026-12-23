"""在此实现并注册自定义学习率调度器，内置调度器由 torch.optim.lr_scheduler 提供。"""

from core import SCHEDULERS, builder


def build_scheduler(config, optimizer):
    return builder.build(config, SCHEDULERS, optimizer = optimizer)

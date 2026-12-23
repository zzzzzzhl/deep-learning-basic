"""在此实现并注册自定义优化器，内置优化器由 torch.optim 提供。"""

from core import OPTIMIZERS, builder


def build_optimizer(config, params, **kwargs):
    """
        构建优化器，未指定学习率时将实际使用的默认值记录到实验配置
    """
    optimizer = builder.build(config, OPTIMIZERS, params = params, **kwargs)
    defaults = getattr(optimizer, "defaults", {})
    if isinstance(config, dict) and "lr" in defaults:
        config.setdefault("lr", defaults["lr"])
    return optimizer

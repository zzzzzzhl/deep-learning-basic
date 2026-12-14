from functools import partial

from torch import nn

from .register import (
    ACTIVATIONS, CALLBACKS, COLLATES, DATA_MODULES, DATASETS, LOSSES, MODELS,
    METRICS, MODULES, NORMS, OPTIMIZERS, POOLINGS, SCHEDULERS, TRANSFORMS,
)


def build_from_config(config, registry, **kwargs):
    """按名称或配置字典创建组件，运行时参数优先于配置。"""
    if isinstance(config, str):
        config = {"type": config}

    config = config.copy()
    name = config.pop("type")
    component = registry.get(name)
    config.update(kwargs)
    return component(**config)


def build_components(configs, registry):
    """批量创建组件，保留配置里指定的实例名称。"""
    components = {}
    for name, config in configs.items():
        components[name] = build_from_config(config, registry)
    return components


def build_activation(activation):
    if activation is None:
        return nn.Identity()
    return build_from_config(activation, ACTIVATIONS)


def build_pooling(pool):
    if pool is None or pool is False:
        return nn.Identity()
    if pool is True:
        pool = {"type": "MaxPool2d", "kernel_size": 2}
    return build_from_config(pool, POOLINGS)

def build_norm(norm, channels):
    """为常用归一化层补齐通道参数，其他参数按配置传入。"""
    if norm is None or norm is False:
        return nn.Identity()
    if norm is True:
        norm = "BatchNorm2d"
    config = {"type": norm} if isinstance(norm, str) else norm.copy()
    name = config["type"]
    if name == "GroupNorm":
        config.setdefault("num_channels", channels)
    elif name in ("BatchNorm1d", "BatchNorm2d", "BatchNorm3d", "SyncBatchNorm",
                  "InstanceNorm1d", "InstanceNorm2d", "InstanceNorm3d"):
        config.setdefault("num_features", channels)
    return build_from_config(config, NORMS)

def build_metrics(configs):
    """绑定指标函数的配置参数，评估时再传入预测和标签。"""
    metrics = {}
    for item in configs:
        config = {"type": item} if isinstance(item, str) else item.copy()
        name = config.pop("name", config["type"].lower())
        if name in metrics:
            raise ValueError(f"指标名称重复，请配置不同的 name 字段：{name}")
        metric = METRICS.get(config.pop("type"))
        metrics[name] = partial(metric, **config) if config else metric
    return metrics

def build_models(config):
    return build_components(config, MODELS)


def build_module(config):
    return build_from_config(config, MODULES)


def build_dataset(config):
    return build_from_config(config, DATASETS)

def build_transform(configs):
    """按配置顺序组合自定义变换和 torchvision 内置变换。"""
    from torchvision.transforms import Compose

    steps = [build_from_config(item, TRANSFORMS) for item in configs]
    return Compose(steps)

def build_data_module(config):
    return build_from_config(config, DATA_MODULES)


def build_collate(config):
    """支持默认组装、直接传入函数或按配置构建组装器。"""
    if config is None or callable(config):
        return config

    collate_fn = build_from_config(config, COLLATES)
    if not callable(collate_fn):
        raise TypeError("collate_fn 必须是可调用对象")
    return collate_fn


def build_loss(config):
    return build_from_config(config, LOSSES)


def build_optimizer(config, params):
    return build_from_config(config, OPTIMIZERS, params=params)


def build_scheduler(config, optimizer):
    if config is None:
        return None
    return build_from_config(config, SCHEDULERS, optimizer=optimizer)


def build_callbacks(config):
    return [build_from_config(item, CALLBACKS) for item in config]

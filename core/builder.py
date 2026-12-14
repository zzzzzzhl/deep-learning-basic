import inspect
from functools import partial

from torch import nn

from .config import component_config
from .register import (
    ACTIVATIONS, CALLBACKS, COLLATES, DATA_MODULES, DATASETS, LOSSES, MODELS,
    METRICS, MODULES, NORMS, OPTIMIZERS, POOLINGS, SCHEDULERS, TRANSFORMS,
)


"""
——————————————————————————————————————————  核心构造类 ————————————————————————————————————————
"""

"""
    核心构造类
    找到对应的模型并且合并默认参数，然后执行
"""

def build_from_config(config, registry, **kwargs):
    _, component, config = _resolve_component(config, registry)
    config.update(kwargs)
    return component(**config)

"""
   循环识别里面多个模型
"""

def build_components(configs, registry, **kwargs):
    components = {}
    for name, config in configs.items():
        components[name] = build_from_config(config, registry, **kwargs)
    return components

"""
    多层组装的部分，多个块直接组成ModuList
"""
def build_layers(configs, in_channels=None):
    layers = nn.ModuleList()
    channels = in_channels

    for config in configs:
        _, component, params = _resolve_component(config, MODULES)
        _set_channels(component, params, channels, ("in_channels",))

        layer = component(**params)
        layers.append(layer)

        channels = _output_channels(layer, params, channels)

    return layers, channels


"""
—————————————————————————————————————————— 多个模块传入直接封装成ModuList ————————————————————————————————————————
"""

"""
    合并配置后，找到对应的组件
"""
def _resolve_component(config, registry):
    config = component_config(registry.name, config)
    name = config.pop("type")
    return name, registry.get(name), config

"""
    兼容补齐，如果没有给下一层的输入通道就拿上一层的输出通道补齐
"""
def _set_channels(component, params, channels, names):
    if channels is None:
        return

    for name in names:
        if name in params:
            return

    try:
        parameters = inspect.signature(component).parameters
    except (TypeError, ValueError):
        return

    for name in names:
        param = parameters.get(name)
        if param is None:
            continue
        if param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            params[name] = channels
            return

"""
    获取一层输出通道，给下一层用
"""
def _output_channels(layer, params, channels):
    if hasattr(layer, "out_channels"):
        return layer.out_channels
    if "out_channels" in params:
        return params["out_channels"]
    return params.get("in_channels", channels)


"""
—————————————————————————————————————————— 具体业务封装 ————————————————————————————————————————
"""

def _build_list(configs, registry, **kwargs):
    components = []
    for config in configs:
        components.append(build_from_config(config, registry, **kwargs))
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
    if norm is None or norm is False:
        return nn.Identity()
    if norm is True:
        norm = "BatchNorm2d"

    _, component, params = _resolve_component(norm, NORMS)
    channel_names = ("num_channels", "num_features", "channels", "in_channels")
    _set_channels(component, params, channels, channel_names)
    return component(**params)


def build_metrics(configs):
    metrics = {}
    for item in configs:
        metric_type, metric, params = _resolve_component(item, METRICS)
        name = params.pop("name", metric_type.lower())
        if name in metrics:
            raise ValueError(f"指标名称重复，请配置不同的 name 字段：{name}")
        if params:
            metric = partial(metric, **params)
        metrics[name] = metric
    return metrics


def build_transform(configs):
    from torchvision.transforms import Compose

    steps = _build_list(configs, TRANSFORMS)
    return Compose(steps)


def build_collate(config):
    if config is None or callable(config):
        return config

    collate_fn = build_from_config(config, COLLATES)
    if not callable(collate_fn):
        raise TypeError("collate_fn 必须是可调用对象")
    return collate_fn


def build_scheduler(config, optimizer):
    if config is None:
        return None
    return build_from_config(config, SCHEDULERS, optimizer=optimizer)


"""
—————————————————————————————————————————— 模型组成的封装 ————————————————————————————————————————
"""

def build_models(config, **kwargs):
    return build_components(config, MODELS, **kwargs)


def build_module(config, **kwargs):
    return build_from_config(config, MODULES, **kwargs)


def build_dataset(config, **kwargs):
    return build_from_config(config, DATASETS, **kwargs)


def build_data_module(config, **kwargs):
    return build_from_config(config, DATA_MODULES, **kwargs)


def build_loss(config, **kwargs):
    return build_from_config(config, LOSSES, **kwargs)


def build_optimizer(config, params, **kwargs):
    return build_from_config(config, OPTIMIZERS, params=params, **kwargs)


def build_callbacks(config, **kwargs):
    return _build_list(config, CALLBACKS, **kwargs)

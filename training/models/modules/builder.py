import inspect

from torch import nn

from core import ACTIVATIONS, MODULES, NORMS, POOLINGS, builder


"""
—————————————————————————————————————————— 网络层组装 ——————————————————————————————————————————
"""

def build_module(config, **kwargs):
    return builder.build(config, MODULES, **kwargs)


def build_layer(config, in_channels = None):
    """
        构建一层并返回输出维度，显式配置的输入维度优先
    """
    if isinstance(config, nn.Module):
        return config, _output_channels(config, {}, in_channels)

    config, component, params = builder.resolve_component(config, MODULES)
    names = (
        "in_channels", "in_features", "embed_dim",
        "num_features", "num_channels", "normalized_shape"
    )
    _set_channels(component, params, in_channels, names, config)

    layer = component(**params)
    return layer, _output_channels(layer, params, in_channels)


def build_layers(configs, in_channels = None):
    """
        按配置顺序组装多层，将上一层的输出维度传给下一层
        列表按下标排列，字典按层名的定义顺序排列
    """
    if isinstance(configs, dict):
        configs = configs.values()

    layers = nn.ModuleList()
    channels = in_channels

    for config in configs:
        layer, channels = build_layer(config, channels)
        layers.append(layer)

    return layers, channels


"""
—————————————————————————————————————————— 激活、池化和归一化 ——————————————————————————————————————————
"""

def build_activation(activation):
    if activation is None:
        return nn.Identity()
    return builder.build(activation, ACTIVATIONS)


def build_pooling(pool):
    if pool is None or pool is False:
        return nn.Identity()
    if pool is True:
        pool = {"type": "MaxPool2d", "kernel_size": 2}
    return builder.build(pool, POOLINGS)


def build_norm(norm, channels):
    if norm is None or norm is False:
        return nn.Identity()
    if norm is True:
        norm = "BatchNorm2d"

    _, component, params = builder.resolve_component(norm, NORMS)
    channel_names = ("num_channels", "num_features", "channels", "in_channels", "normalized_shape")
    _set_channels(component, params, channels, channel_names)
    return component(**params)


"""
—————————————————————————————————————————— 网络层维度推算 ——————————————————————————————————————————
"""

def _set_channels(component, params, channels, names, config = None):
    """
        按构造函数的参数名补齐输入维度，用户配置优先于推算值和默认值
    """
    if channels is None:
        return

    if config is None:
        config = params

    try:
        parameters = inspect.signature(component).parameters
    except (TypeError, ValueError):
        return

    for name in names:
        param = parameters.get(name)
        if param is not None and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            if name not in config:
                params[name] = channels
            return


def _output_channels(layer, params, channels):
    """
        获取一层输出通道，给下一层用
    """
    for name in ("out_channels", "out_features", "embed_dim"):
        value = getattr(layer, name, params.get(name))
        if value is not None:
            return value
    return params.get("in_channels", channels)

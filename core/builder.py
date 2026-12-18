import inspect
from functools import partial

from torch import nn
from torch.utils.data import ConcatDataset

from .config import ConfigManager
from .register import (
    ACTIVATIONS, CALLBACKS, COLLATES, DATASETS, LOSSES, MODELS,
    METRICS, MODULES, NORMS, OPTIMIZERS, POOLINGS, RENDERERS, SCHEDULERS, SPLITTERS, TRANSFORMS,
)


"""
——————————————————————————————————————————  核心构造类 ————————————————————————————————————————
"""

def build_from_config(config, registry, **kwargs):
    """
        核心构造类
        找到对应的模型并且合并默认参数，然后执行
    """
    _, component, config = _resolve_component(config, registry)
    config.update(kwargs)
    return component(**config)

def build_components(configs, registry, **kwargs):
    """
       循环识别里面多个模型
    """
    components = {}
    for name, config in configs.items():
        components[name] = build_from_config(config, registry, **kwargs)
    return components

def build_layers(configs, in_channels=None):
    """
        多层组装的部分，多个块直接组成ModuList
    """
    import models

    layers = nn.ModuleList()
    channels = in_channels

    for config in configs:
        _, component, params = _resolve_component(config, MODULES)
        _set_channels(component, params, channels, ("in_channels",))

        layer = component(**params)
        layers.append(layer)

        channels = _output_channels(layer, params, channels)

    return layers, channels


def build_datasets(configs, transform = None):
    """
        单个配置直接创建数据集，多个配置按顺序拼接，未配置时返回 None
    """
    from datasets.utils import get_classes

    if not configs:
        return None

    if isinstance(configs, (dict, str)):
        configs = [configs]

    datasets = []
    classes = None
    for config in configs:
        if transform is None:
            dataset = build_dataset(config)
        else:
            dataset = build_dataset(config, transform = transform)

        names = get_classes(dataset)
        if names is not None:
            names = tuple(names)
            if classes is not None and names != classes:
                raise ValueError("拼接数据集的类别或顺序不一致，请先统一类别编号")
            classes = names

        datasets.append(dataset)

    if len(datasets) == 1:
        return datasets[0]

    return ConcatDataset(datasets)


"""
—————————————————————————————————————————— 多个模块传入直接封装成ModuList ————————————————————————————————————————
"""

def _resolve_component(config, registry):
    """
        合并配置后，找到对应的组件
    """
    config = ConfigManager.component_config(registry.name, config)
    name = config.pop("type")
    return name, registry.get(name), config

def _set_channels(component, params, channels, names):
    """
        兼容补齐，如果没有给下一层的输入通道就拿上一层的输出通道补齐
    """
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
        if param is not None and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            params[name] = channels
            return

def _output_channels(layer, params, channels):
    """
        获取一层输出通道，给下一层用
    """
    channels = params.get("in_channels", channels)
    channels = params.get("out_channels", channels)
    return getattr(layer, "out_channels", channels)


"""
—————————————————————————————————————————— 具体业务封装 ————————————————————————————————————————
"""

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
    import tasks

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


def _build_callable(config, registry, **kwargs):
    _, component, params = _resolve_component(config, registry)
    params.update(kwargs)

    if inspect.isfunction(component):
        return partial(component, **params)

    return component(**params)


def build_transform(configs, *, image_only=False):
    """根据配置构建数据预处理组件。"""
    if configs is None:
        return None

    import datasets.transforms
    from torchvision.transforms import Compose

    if callable(configs):
        transform = configs
    else:
        steps = []
        for config in configs:
            step = _build_callable(config, TRANSFORMS)
            steps.append(step)
        transform = Compose(steps)

    if image_only:
        return partial(datasets.transforms.image_transform, transform=transform)
    return transform


def build_image_transform(configs):
    return build_transform(configs, image_only=True)


def build_splitter(config):
    """
        创建数据划分函数，输入数据集，返回训练集和验证集
    """
    if config is None or callable(config):
        return config

    import datasets

    return _build_callable(config, SPLITTERS)


def build_collate(config):
    if config is None or callable(config):
        return config

    import datasets

    collate_fn = _build_callable(config, COLLATES)
    if not callable(collate_fn):
        raise TypeError("collate_fn 必须是可调用对象")
    return collate_fn


def build_data_components(config):
    """
        将预处理绑定到对应的数据集，首次请求时再读取数据
    """
    from datasets.utils import split_train_val

    components = ConfigManager.data_config(config)
    train = components.pop("train_datasets", None)
    val = components.pop("val_datasets", None)
    test = components.pop("test_datasets", None)
    splitter = build_splitter(components.pop("splitter"))

    image_only = components.pop("image_only")
    train_transform = build_transform(components.pop("train_transform", None), image_only = image_only)
    val_transform = build_transform(components.pop("val_transform", None), image_only = image_only)
    test_transform = build_transform(components.pop("test_transform", None), image_only = image_only)
    if test_transform is None:
        test_transform = val_transform

    sources = {}
    if splitter is not None:
        if val:
            raise ValueError("不能同时配置 splitter 和 val_datasets")
        if not train:
            raise ValueError("使用 splitter 时需要配置 train_datasets")
        source = partial(build_datasets, train)
        sources["train_val"] = partial(
            split_train_val, source, splitter, train_transform, val_transform
        )
    else:
        if train:
            sources["train"] = partial(build_datasets, train, train_transform)
        if val:
            sources["val"] = partial(build_datasets, val, val_transform)
    if test:
        sources["test"] = partial(build_datasets, test, test_transform)

    components["sources"] = sources
    components["collate_fn"] = build_collate(components["collate_fn"])
    return components


def build_renderer(config, **kwargs):
    """
        直接使用传入的绘图函数，或根据注册名称和配置创建绘图函数
    """
    if callable(config):
        return config

    name = config if isinstance(config, str) else config["type"]
    if name == "feature_map":
        import tasks
    elif name in ("curve_grid", "detection"):
        import callbacks

    return _build_callable(config, RENDERERS, **kwargs)


def build_scheduler(config, optimizer):
    if config is None:
        return None
    return build_from_config(config, SCHEDULERS, optimizer=optimizer)


"""
—————————————————————————————————————————— 模型组成的封装 ————————————————————————————————————————
"""

def build_models(config, **kwargs):
    import models

    return build_components(config, MODELS, **kwargs)


def build_module(config, **kwargs):
    import models

    return build_from_config(config, MODULES, **kwargs)


def build_dataset(config, **kwargs):
    import datasets

    return build_from_config(config, DATASETS, **kwargs)


def build_loss(config, **kwargs):
    import tasks

    return _build_callable(config, LOSSES, **kwargs)


def build_optimizer(config, params, **kwargs):
    return build_from_config(config, OPTIMIZERS, params=params, **kwargs)


def build_hooks(visualization, stage):
    """
        单独构建当前阶段的特征图钩子，普通钩子也可以直接通过任务注册
    """
    from tasks import FeatureMapHook

    hooks = {}
    for name, config in visualization.items():
        if config["source"] != "feature_map" or not config["enabled"] or config["stage"] != stage:
            continue
        if stage == "train" and config.get("interval", 1) <= 0:
            continue
        renderer = build_renderer(config["renderer"])
        hooks[name] = FeatureMapHook(config, renderer)
    return hooks


def build_renderers(visualization, stage, classes = None):
    """
        创建曲线和检测回调使用的绘图函数，按需绑定数据集的类别名称
    """
    renderers = {}
    for name, item in visualization.items():
        if item["source"] == "feature_map" or not item["enabled"] or item["stage"] != stage:
            continue

        settings = item.copy()
        renderer = build_renderer(settings["renderer"])
        if settings["source"] == "detection":
            parameter = inspect.signature(renderer).parameters.get("classes")
            if parameter is not None and parameter.default is inspect.Parameter.empty:
                if classes is None:
                    raise ValueError("检测绘图需要数据集提供类别名称，或在 renderer 中配置 classes")
                renderer = partial(renderer, classes = classes)

        settings["renderer"] = renderer
        renderers[name] = settings

    return renderers


def build_callbacks(config, stage = None, classes = None, visualization = None, **kwargs):
    """
        只创建当前阶段的回调，曲线和检测结果共用一个可视化回调
    """
    import callbacks

    if stage not in (None, "train", "eval"):
        raise ValueError("回调阶段必须为 train 或 eval")

    result = []
    for item in config:
        params = ConfigManager.component_config("callbacks", item)
        if not params.pop("enabled", True):
            continue

        name = params.pop("type")
        callback_stage = params.pop("stage", "train")
        if callback_stage not in ("train", "eval"):
            raise ValueError(f"{name} 的 stage 必须为 train 或 eval")
        if stage is not None and callback_stage != stage:
            continue

        component = CALLBACKS.get(name)
        supported_stage = getattr(component, "supported_stage", None)
        if supported_stage is not None and callback_stage != supported_stage:
            raise ValueError(f"{name} 回调仅支持 {supported_stage} 阶段")

        params.update(kwargs)
        result.append(component(**params))

    if visualization:
        renderers = build_renderers(visualization, stage, classes)
        if renderers:
            component = CALLBACKS.get("visualization")
            result.append(component(renderers))
    return result

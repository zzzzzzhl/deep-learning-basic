import inspect
from functools import partial
from pathlib import Path

from torch import nn

from .config import Config
from .register import (
    ACTIVATIONS, CALLBACKS, LOSSES, MODELS,
    METRICS, MODULES, NORMS, OPTIMIZERS, POOLINGS, RENDERERS, SCHEDULERS,
)


"""
—————————————————————————————————————————— 通用组件构建 ——————————————————————————————————————————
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


def build_callable(config, registry, **kwargs):
    """
        未配置时返回 None，已配置时构建可调用对象
    """
    if config is None:
        return None

    name, component, params = _resolve_component(config, registry)
    params.update(kwargs)

    if inspect.isfunction(component):
        return partial(component, **params)

    instance = component(**params)
    if not callable(instance):
        raise TypeError(f"{name} 必须是可调用对象")
    return instance


"""
—————————————————————————————————————————— 组件配置与参数解析 ——————————————————————————————————————————
"""

def merge_component_config(defaults, config):
    """
        保留相同组件的默认参数，允许单独替换子模块
    """
    return Config.merge_config(_component_defaults(defaults, config), config)


def _component_defaults(defaults, config):
    """
        替换组件类型时，不继承原组件的参数
    """
    if not isinstance(defaults, dict) or not isinstance(config, dict):
        return defaults
    if "type" in defaults and "type" in config and defaults["type"] != config["type"]:
        return {}

    params = defaults.copy()
    for key, value in config.items():
        if key in defaults and isinstance(value, dict):
            params[key] = _component_defaults(defaults[key], value)
    return params


def _resolve_component(config, registry):
    """
        根据名称找到组件，合并该组件自己提供的默认参数
    """
    if isinstance(config, str):
        config = {"type": config}

    params = config.copy()
    name = params.pop("type")
    component = registry.get(name)
    defaults = getattr(component, "default_config", None)
    if defaults is not None:
        params = merge_component_config(defaults, params)
    return name, component, params


"""
—————————————————————————————————————————— 网络层组装与维度推算 ——————————————————————————————————————————
"""

def build_layer(config, in_channels = None):
    """
        构建一层并返回输出维度，显式配置的输入维度优先
    """
    import models

    if isinstance(config, nn.Module):
        return config, _output_channels(config, {}, in_channels)

    if isinstance(config, str):
        config = {"type": config}

    _, component, params = _resolve_component(config, MODULES)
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


"""
—————————————————————————————————————————— 网络层与指标构建 ——————————————————————————————————————————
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
    channel_names = ("num_channels", "num_features", "channels", "in_channels", "normalized_shape")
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


"""
—————————————————————————————————————————— 实验配置 ——————————————————————————————————————————
"""

def build_config(config_path, overrides = None):
    """
        读取实验配置，补齐各模块的默认参数
    """
    config = Config.load(config_path, overrides)
    config.setdefault("run_mode", "train")
    config["trainer"] = build_trainer_config(config.get("trainer"))
    config["evaluator"] = build_evaluator_config(config.get("evaluator"))
    config["visualization"] = build_visualization_config(config.get("visualization"))
    config["data"] = build_data_config(config.get("data"))
    return config


def build_trainer_config(config = None):
    """
        未指定训练轮数时训练一轮，val_interval 为 0 时不验证
    """
    defaults = {
        "device": "auto",
        "epochs": 1,
        "val_interval": 0,
        "resume_path": None
    }
    return Config.merge_config(defaults, config or {})


def build_evaluator_config(config = None):
    """
        默认评测整个测试集，独立评测时指定权重路径
    """
    defaults = {
        "checkpoint_path": None,
        "mode": "all",
        "index": 0,
        "batch_indices": None
    }
    return Config.merge_config(defaults, config or {})


def build_data_config(config = None):
    """
        合并数据加载的默认参数和用户配置
    """
    defaults = {
        "batch_size": 64,
        "num_workers": 2,
        "splitter": None,
        "collate_fn": None
    }
    return Config.merge_config(defaults, config or {})


"""
—————————————————————————————————————————— 管理器构建 ——————————————————————————————————————————
"""

def build_model_manager(config):
    """
        按配置名称构建模型，交给同一个模型管理器
    """
    from models import ModelManager

    models = build_models(config)
    return ModelManager(models)


def build_data_manager(config, stage, manager = None):
    """
        按阶段构建并注册加载器，已注册的阶段直接复用
    """
    from datasets import DataManager
    from datasets.dataloader import create_dataloaders

    if manager is None:
        manager = DataManager()

    if stage in manager.loaders:
        return manager

    loaders = create_dataloaders(config, stage)
    for name, loader in loaders.items():
        manager.register(name, loader)

    return manager


def build_callback_manager(config, stage, **kwargs):
    """
        训练和评测分别创建回调管理器，只注册当前阶段的回调
    """
    from callbacks import CallbackManager

    callbacks = build_callbacks(config, stage = stage, **kwargs)
    return CallbackManager(callbacks)


def build_hook_manager(visualization, stage, task, *, directory = None, normalize = None):
    """
        复用任务的钩子管理器，只更新当前阶段的注册信息
    """
    manager = task.hook_manager
    hooks = build_hooks(visualization, stage, directory = directory, normalize = normalize)
    manager.clear_stage(stage)
    for name, hook in hooks.items():
        task.register_hook(name, hook, stage = stage)

    return manager


"""
—————————————————————————————————————————— 模型、任务与优化器 ——————————————————————————————————————————
"""

def build_models(config, **kwargs):
    import models

    return build_components(config, MODELS, **kwargs)


def build_module(config, **kwargs):
    import models

    return build_from_config(config, MODULES, **kwargs)


def build_task(config, model_manager):
    """
        将实验配置和已有模型交给任务模块组装
    """
    from tasks import create_task

    return create_task(config, model_manager)


def build_loss(config, **kwargs):
    import tasks

    return build_callable(config, LOSSES, **kwargs)


def build_optimizer(config, params, **kwargs):
    """
        未指定学习率时使用对应优化器自身的默认值
    """
    return build_from_config(config, OPTIMIZERS, params = params, **kwargs)


def build_scheduler(config, optimizer):
    if config is None:
        return None
    return build_from_config(config, SCHEDULERS, optimizer=optimizer)


"""
—————————————————————————————————————————— 可视化配置与样本选择 ——————————————————————————————————————————
"""

def build_visualization_config(config = None):
    """
        按 type 构建绘图配置，同一种可视化类型可以配置多份
    """
    defaults = {
        "curve": {
            "enabled": True,
            "requires_samples": False,
            "stage": "train",
            "event": "on_train_end",
            "renderer": "curve_grid",
            "save_dir": "outputs/curves"
        },
        "feature_map": {
            "enabled": False,
            "requires_samples": True,
            "stage": "train",
            "renderer": "feature_map",
            "save_dir": "outputs/features",
            "layers": "block",
            "layer_names": [],
            "max_channels": None
        },
        "detection": {
            "enabled": False,
            "requires_samples": True,
            "stage": "eval",
            "renderer": "detection",
            "save_dir": "outputs/predictions"
        }
    }

    items = {}
    for name in defaults:
        items[name] = {}
    items.update(config or {})
    visualization = {}
    for name, item in items.items():
        visualization_type = item.get("type", name)
        settings = Config.merge_config(defaults[visualization_type], item)
        settings["type"] = visualization_type
        if settings["requires_samples"]:
            settings = _build_sample_config(settings)
            if settings["split"] == "val" and settings["save_dir"] == defaults[visualization_type]["save_dir"]:
                settings["save_dir"] = str(Path(settings["save_dir"]) / "val")
        visualization[name] = settings
    return visualization


def _build_sample_config(config):
    """
        训练时默认缓存固定样本，评测和按批绘图时使用当前批次
    """
    train = config["stage"] == "train"
    event = "on_batch_end"
    if train and config.get("mode") != "all":
        event = "on_epoch_end"

    defaults = {
        "split": "train" if train else "test",
        "event": event,
        "fixed": train and config.get("event", event) != "on_batch_end",
        "interval": 1,
        "mode": "image",
        "index": 0,
        "image_indices": None,
        "batch_indices": None,
        "max_images": None
    }
    return Config.merge_config(defaults, config)


"""
—————————————————————————————————————————— 钩子与绘图函数 ——————————————————————————————————————————
"""

def build_hooks(visualization, stage, *, directory = None, normalize = None):
    """
        单独构建当前阶段的特征图钩子，普通钩子也可以直接通过任务注册
    """
    from tasks import FeatureMapHook

    hooks = {}
    for name, item in visualization.items():
        if item["type"] != "feature_map" or not item["enabled"] or item["stage"] != stage:
            continue
        if stage == "train" and item.get("interval", 1) <= 0:
            continue
        config = _resolve_output_paths(item, directory)
        renderer = build_renderer(config["renderer"])
        # 需要还原输入图片的绘图函数复用数据集的归一化参数
        if normalize is not None and "normalize" in inspect.signature(renderer).parameters:
            renderer = partial(renderer, normalize = normalize)
        hooks[name] = FeatureMapHook(config, renderer)
    return hooks


def build_renderers(visualization, stage, classes = None, *, directory = None):
    """
        创建曲线和检测回调使用的绘图函数，按需绑定数据集的类别名称
    """
    renderers = {}
    for name, item in visualization.items():
        if item["type"] == "feature_map" or not item["enabled"] or item["stage"] != stage:
            continue

        settings = _resolve_output_paths(item, directory)
        renderer = build_renderer(settings["renderer"])
        if settings["type"] == "detection":
            parameter = inspect.signature(renderer).parameters.get("classes")
            if parameter is not None and parameter.default is inspect.Parameter.empty:
                if classes is None:
                    raise ValueError("检测绘图需要数据集提供类别名称，或在 renderer 中配置 classes")
                renderer = partial(renderer, classes = classes)

        settings["renderer"] = renderer
        renderers[name] = settings

    return renderers


def build_renderer(config, **kwargs):
    """
        直接使用传入的绘图函数，或根据注册名称和配置创建绘图函数
    """
    if callable(config):
        return config

    name = config if isinstance(config, str) else config["type"]
    if name in ("feature_map", "attention_map"):
        import tasks
    elif name in ("curve_grid", "detection"):
        import callbacks

    return build_callable(config, RENDERERS, **kwargs)


"""
—————————————————————————————————————————— 回调配置与构建 ——————————————————————————————————————————
"""

def build_callback_config(config = None):
    """
        按名称独立覆盖训练日志、评测日志和权重保存配置
    """
    import callbacks

    defaults = {
        "train_logger": {
            "type": "logger",
            "stage": "train",
            "log_file": "outputs/train.log"
        },
        "eval_logger": {
            "type": "logger",
            "stage": "eval",
            "log_file": "outputs/evaluate.log"
        },
        "checkpoint": {
            "type": "checkpoint",
            "stage": "train"
        }
    }
    items = merge_component_config(defaults, config or {})
    for name, item in items.items():
        if not item.get("enabled", True):
            continue
        callback_type, _, params = _resolve_component(item, CALLBACKS)
        items[name] = {"type": callback_type, **params}
    return items


def build_callbacks(config = None, stage = None, classes = None, visualization = None,
                    *, directory = None, **kwargs):
    """
        只创建当前阶段的回调，曲线和检测结果共用一个可视化回调
    """
    if stage not in (None, "train", "eval"):
        raise ValueError("回调阶段必须为 train 或 eval")

    result = {}
    for name, params in build_callback_config(config).items():
        if not params.pop("enabled", True):
            continue

        callback_type = params.pop("type")
        callback_stage = params.pop("stage", "train")
        if callback_stage not in ("train", "eval"):
            raise ValueError(f"{name} 的 stage 必须为 train 或 eval")
        if stage is not None and callback_stage != stage:
            continue

        component = CALLBACKS.get(callback_type)
        supported_stage = getattr(component, "supported_stage", None)
        if supported_stage is not None and callback_stage != supported_stage:
            raise ValueError(f"{name} 回调仅支持 {supported_stage} 阶段")

        params.update(kwargs)
        params = _resolve_output_paths(params, directory)
        result[name] = component(**params)

    if visualization:
        renderers = build_renderers(visualization, stage, classes, directory = directory)
        if renderers:
            component = CALLBACKS.get("visualization")
            result["visualization"] = component(renderers)
    return result


"""
—————————————————————————————————————————— 输出路径解析 ——————————————————————————————————————————
"""

def _resolve_output_paths(config, directory):
    """
        按实验目录解析日志和输出路径，保留配置中的原始路径
    """
    params = config.copy()
    if directory is None:
        return params

    for key in ("log_file", "save_dir"):
        if params.get(key) is not None:
            params[key] = str(Path(directory) / params[key])
    return params

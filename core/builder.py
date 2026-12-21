import inspect
from functools import partial
from pathlib import Path

from torch import nn

from .config import Config
from .register import (
    ACTIVATIONS, CALLBACKS, CAPTURES, LOSSES, MODELS,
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
    config.setdefault("hooks", {})
    config["visualization"] = build_visualization_config(config.get("visualization", {}), config["hooks"])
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

def build_visualization_config(config, hooks):
    """
        绘图函数声明要读取的数据，显式引用的钩子提供网络层和采集参数
    """
    import callbacks
    import tasks.captures

    items = {}
    if not any(item.get("renderer") == "loss_curve" for item in config.values()):
        items["loss_curve"] = {"renderer": "loss_curve"}
    items.update(config)

    visualization = {}
    for name, item in items.items():
        if not item.get("enabled", True):
            continue

        renderer = item["renderer"]
        spec = RENDERERS.specs[renderer]
        settings = {"stage": "train", "interval": 1, "save_dir": f"outputs/{name}", **spec["defaults"]}
        if "hook" in item:
            hook = hooks[item["hook"]]
            if not hook.get("enabled", True):
                continue
            settings.update(hook)
        settings.update(item)
        settings["requires"] = list(spec["requires"])
        settings["per_sample"] = spec["per_sample"]
        if settings["interval"] <= 0:
            continue

        if spec["per_sample"]:
            settings = _build_sample_config(settings)
            settings["captures"] = _required_captures(settings)
            if settings["split"] == "val" and "save_dir" not in item:
                settings["save_dir"] = str(Path(settings["save_dir"]) / "val")
        else:
            settings.setdefault("event", "on_train_end")
        visualization[name] = settings
    return visualization


def _required_captures(settings):
    """
        只为中间层数据补充采集组件，其他依赖直接从数据存储中读取
    """
    captures = {}
    for item in settings.get("captures", []):
        name = item.get("name", item["type"])
        captures[name] = item.copy()

    for name in settings["requires"]:
        if name in CAPTURES:
            captures.setdefault(name, {"type": name})

    for item in captures.values():
        if item["type"] == "gradients" and "targets" in settings:
            item.setdefault("targets", settings["targets"])
    return list(captures.values())


def _build_sample_config(config):
    """
        样本默认保留到指定事件结束，按批保存时使用当前批次
    """
    stage = config.get("stage", "train")
    scope = config.get("scope", "temporary")
    train = stage == "train"
    event = "on_batch_end"
    if train and scope != "batch" and config.get("mode") != "all":
        event = "on_epoch_end"
    event = config.get("event", event)

    if scope == "batch" and event != "on_batch_end":
        raise ValueError("batch 数据只保留到 on_batch_end")
    if scope == "epoch" and (not train or event == "on_train_end"):
        raise ValueError("epoch 数据只保留到训练阶段的 on_epoch_end")

    defaults = {
        "stage": stage,
        "scope": scope,
        "split": "train" if train else "test",
        "event": event,
        "fixed": train and event != "on_batch_end",
        "interval": 1,
        "mode": "image",
        "index": 0,
        "layers": "block"
    }
    return Config.merge_config(defaults, config)


"""
—————————————————————————————————————————— 钩子与绘图函数 ——————————————————————————————————————————
"""

def build_sample_requests(hooks, visualization, stage):
    """
        引用同一个钩子的绘图配置各自调度，未被引用的钩子独立采集
    """
    requests = {}
    referenced = set()
    for name, config in visualization.items():
        if "hook" in config:
            referenced.add(config["hook"])
        if config["stage"] == stage and config["per_sample"]:
            requests[name] = config

    for name, hook in hooks.items():
        if name in referenced or not hook.get("enabled", True):
            continue
        if hook.get("stage", "train") != stage or hook.get("interval", 1) <= 0:
            continue
        if name in requests:
            raise ValueError(f"独立钩子与绘图配置重名：{name}")
        config = _build_sample_config(hook)
        config.setdefault("requires", [])
        config.setdefault("captures", [{"type": "features"}])
        requests[name] = config
    return requests


def build_captures(configs):
    """
        按名称构建单层采集组件
    """
    import tasks.captures

    captures = {}
    for item in configs:
        config = item.copy()
        name = config.pop("name", config["type"])
        captures[name] = build_callable(config, CAPTURES)
    return captures


def build_renderers(visualization, stage, *, classes, normalize, directory):
    """
        按注册信息绑定实验上下文和绘图参数，运行时数据由回调提供
    """
    context = {"classes": classes, "normalize": normalize}
    renderers = {}
    for name, config in visualization.items():
        if config["stage"] != stage:
            continue
        renderer = config["renderer"]
        spec = RENDERERS.specs[renderer]
        params = {}
        for key in spec["context"]:
            params[key] = context[key]
        params.update(config.get("params", {}))

        settings = _resolve_output_paths(config, directory)
        settings["filename"] = spec["filename"]
        settings["renderer"] = build_callable({"type": renderer, **params}, RENDERERS)
        renderers[name] = settings
    return renderers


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


def build_callbacks(config, stage, *, directory = None, renderers = None):
    """
        只创建当前阶段的回调，所有绘图共用一个可视化回调
    """
    result = {}
    for name, params in build_callback_config(config).items():
        if not params.pop("enabled", True):
            continue

        callback_type = params.pop("type")
        callback_stage = params.pop("stage", "train")
        if callback_stage not in ("train", "eval"):
            raise ValueError(f"{name} 的 stage 必须为 train 或 eval")
        if callback_stage != stage:
            continue

        component = CALLBACKS.get(callback_type)
        supported_stage = getattr(component, "supported_stage", None)
        if supported_stage is not None and callback_stage != supported_stage:
            raise ValueError(f"{name} 回调仅支持 {supported_stage} 阶段")

        params = _resolve_output_paths(params, directory)
        result[name] = component(**params)

    if renderers:
        result["visualization"] = CALLBACKS.get("visualization")(renderers)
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

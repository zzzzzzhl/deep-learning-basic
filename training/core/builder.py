import inspect
from functools import partial

from .config import Config


"""
—————————————————————————————————————————— 管理器与任务构建 ——————————————————————————————————————————
"""

def build_manager(config, manager_class, **kwargs):
    """
        从实验配置中读取管理器对应的配置，构建后共用同一份生效配置

        @param manager_class 通过 config_key 指定配置字段，None 表示直接使用完整实验配置
    """
    key = manager_class.config_key
    if key is None:
        return manager_class.build(config, **kwargs)

    manager = manager_class.build(config.get(key), **kwargs)
    config[key] = manager.config
    return manager


def build_model_manager(config):
    """
        按配置名称构建模型，交给同一个模型管理器
    """
    from models import ModelManager

    return build_manager(config, ModelManager)


def build_data_manager(config, stage = None, manager = None, **kwargs):
    """
        按阶段构建并注册加载器，已注册的阶段直接复用
    """
    from datasets import DataManager

    trainer = config.get("trainer") or {}
    kwargs.setdefault("cpu_threads", trainer.get("cpu_threads"))
    return build_manager(config, DataManager, stage = stage, manager = manager, **kwargs)


def build_monitoring_manager(config, **kwargs):
    """
        创建实验共用的监控管理器，绑定任务的钩子
    """
    from monitoring import MonitoringManager

    return build_manager(config, MonitoringManager, **kwargs)


def build_hook_manager(config, manager = None):
    """
        根据网络层和挂载函数构建钩子管理器
    """
    from monitoring.hooks import HookManager

    return build_manager(config, HookManager, manager = manager)


def build_callback_manager(config):
    """
        根据实验配置构建回调管理器，进入阶段时再创建回调
    """
    from monitoring.callbacks import CallbackManager

    return build_manager(config, CallbackManager)


def build_task(config, model_manager):
    """
        将实验配置和已有模型交给任务模块组装
    """
    from tasks import BaseTask

    return BaseTask.build(config, model_manager)


"""
—————————————————————————————————————————— 通用组件构建 ——————————————————————————————————————————
"""

def build(config, registry, *, context = None, **kwargs):
    """
        按注册器的约定构建组件，延迟执行的函数在调用时接收数据
    """
    if config is None:
        return None

    config, component, params = resolve_component(config, registry, context)
    for name, value in kwargs.items():
        params[name] = Config.copy_config(value)

    if registry.defer and inspect.isfunction(component):
        if params:
            return partial(component, **params)
        return component

    instance = component(**params)
    if registry.defer and not callable(instance):
        raise TypeError(f"{config['type']} 必须是可调用对象")
    return instance


def build_components(configs, registry, **kwargs):
    """
        按配置名称构建多个组件，返回名称和实例的对应关系
    """
    components = {}
    for name, config in configs.items():
        components[name] = build(config, registry, **kwargs)
    return components


"""
—————————————————————————————————————————— 组件配置与参数解析 ——————————————————————————————————————————
"""

def split_param(config, name, default = None):
    """
        提取指定字段，返回字段值和其余参数，保留原配置
    """
    params = dict(config)
    value = params.pop(name, default)
    return value, params


def resolve_component(config, registry, context = None):
    """
        查找组件，按静态默认值、动态默认值、用户配置的顺序合并参数
        返回原始配置、组件和独立的构建参数

        @param context 提供给组件 build_params 的上下文，组件只需返回动态默认值
    """
    if isinstance(config, str):
        config = {"type": config}

    params = Config.copy_config(config)
    name = params.pop("type")
    component = registry.get(name)
    defaults = getattr(component, "default_config", {})

    if context is not None:
        build_params = getattr(component, "build_params", None)
        if build_params is not None:
            dynamic = build_params(params, context)
            defaults = merge_component_config(defaults, dynamic)

    if defaults:
        params = merge_component_config(Config.copy_config(defaults), params)
    return config, component, params


def merge_component_config(defaults, config):
    """
        保留相同组件的默认参数，允许单独替换子模块
    """
    if not isinstance(defaults, dict) or not isinstance(config, dict):
        return config

    # 替换组件类型时，不继承原组件的参数
    if "type" in defaults and "type" in config and defaults["type"] != config["type"]:
        defaults = {}

    params = Config.merge_config(defaults, config, recursive = False)
    for key, value in config.items():
        if key in defaults and isinstance(value, dict):
            params[key] = merge_component_config(defaults[key], value)
    return params

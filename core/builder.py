from core.register import (
    MODELS, MODULES, DATASETS, DATA_MODULES,
    LOSSES, OPTIMIZERS, SCHEDULERS, CALLBACKS,
)


def build_from_config(config, registry, **kwargs):
    """按注册名创建组件，运行时参数优先于配置。"""
    config = config.copy()
    name = config.pop("type")
    cls = registry.get(name)

    config.update(kwargs)

    return cls(**config)


def build_components(configs, registry):
    """批量创建组件，保留配置里指定的实例名称。"""
    components = {}

    for name, config in configs.items():
        components[name] = build_from_config(config, registry)

    return components


def build_models(config):
    return build_components(config, MODELS)


def build_module(config):
    return build_from_config(config, MODULES)


def build_dataset(config):
    return build_from_config(config, DATASETS)


def build_data_module(config):
    return build_from_config(config, DATA_MODULES)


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

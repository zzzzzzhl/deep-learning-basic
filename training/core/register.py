from importlib import import_module


class Registry:
    """
        只注册外部配置可以选择的组件，内部辅助对象由所属模块直接创建
    """

    def __init__(self, name, builtin_module = None, *, defer = False):
        """
            @param builtin_module 自定义组件未命中时查找的模块路径，例如 torch.nn
            @param defer 延迟执行注册的函数，构建时只绑定参数，注册的类仍直接实例化
        """
        self.name = name
        self.builtin_module = builtin_module
        self.defer = defer
        self._modules = {}
        self._metadata = {}

    def register(self, name, **metadata):
        """
            注册时传入元数据，构建时通过 get_metadata(name) 读取

            @param metadata 除 name 外的关键字参数，省略时保存空字典
                例如 register("detection", requires = ("sample", "target", "prediction"))
                读取时用 metadata["requires"] 获取依赖，元数据不会自动传给组件
        """
        def decorator(component):
            self._modules[name] = component
            self._metadata[name] = metadata
            return component

        return decorator

    def get(self, name):
        """
            优先查找自定义组件，再查找内置模块
        """
        if name in self._modules:
            return self._modules[name]

        if self.builtin_module is not None and not name.startswith("_"):
            module = import_module(self.builtin_module)
            component = getattr(module, name, None)
            if callable(component):
                return component

        raise KeyError(f"{self.name} 中找不到组件 {name!r}")

    def get_metadata(self, name):
        """
            读取注册时声明的元数据，实验配置应另行合并，避免修改共享的注册信息
        """
        return self._metadata[name]

    def __contains__(self, name):
        return name in self._modules


"""
—————————————————————————————————————————— 组件注册器 ——————————————————————————————————————————
"""

MODULES = Registry("modules", "torch.nn")
ACTIVATIONS = Registry("activations", "torch.nn")
POOLINGS = Registry("poolings", "torch.nn")
NORMS = Registry("norms", "torch.nn")
METRICS = Registry("metrics", defer = True)
MODELS = Registry("models", "torchvision.models")
TASKS = Registry("tasks")
DATASETS = Registry("datasets", "torchvision.datasets")
SPLITTERS = Registry("splitters", defer = True)
COLLATES = Registry("collates", defer = True)
LOSSES = Registry("losses", "torch.nn", defer = True)
TRANSFORMS = Registry("transforms", "torchvision.transforms", defer = True)
CALLBACKS = Registry("callbacks")
HOOKS = Registry("hooks", defer = True)
SAMPLE_TRANSFORMS = Registry("sample_transforms", defer = True)
VISUALIZATION_PROVIDERS = Registry("visualization_providers", defer = True)
CAPTURES = Registry("captures", defer = True)
RENDERERS = Registry("renderers")
OPTIMIZERS = Registry("optimizers", "torch.optim")
SCHEDULERS = Registry("schedulers", "torch.optim.lr_scheduler")


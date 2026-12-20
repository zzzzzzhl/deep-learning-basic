from importlib import import_module


class Registry:
    """优先查找自定义组件，未命中时再从指定的内置模块查找。"""

    def __init__(self, name, builtin_module=None):
        self.name = name
        self.builtin_module = builtin_module
        self._modules = {}

    def register(self, name):
        def decorator(component):
            if name in self._modules:
                raise KeyError(f"{self.name} 中的 {name} 已经注册")

            self._modules[name] = component
            return component

        return decorator

    def get(self, name):
        if name in self._modules:
            return self._modules[name]

        if self.builtin_module is not None:
            # 按需导入，使用自定义组件时无需提前加载 torchvision。
            module = import_module(self.builtin_module)
            component = getattr(module, name, None)
            if not name.startswith("_") and callable(component):
                return component

        raise KeyError(f"{self.name} 中找不到组件 {name!r}")

    def __contains__(self, name):
        return name in self._modules


MODULES = Registry("modules", "torch.nn")
ACTIVATIONS = Registry("activations", "torch.nn")
POOLINGS = Registry("poolings", "torch.nn")
NORMS = Registry("norms", "torch.nn")
METRICS = Registry("metrics")
MODELS = Registry("models", "torchvision.models")
TASKS = Registry("tasks")
DATASETS = Registry("datasets", "torchvision.datasets")
SPLITTERS = Registry("splitters")
COLLATES = Registry("collates")
LOSSES = Registry("losses", "torch.nn")
TRANSFORMS = Registry("transforms", "torchvision.transforms")
CALLBACKS = Registry("callbacks")
RENDERERS = Registry("renderers")
OPTIMIZERS = Registry("optimizers", "torch.optim")
SCHEDULERS = Registry("schedulers", "torch.optim.lr_scheduler")


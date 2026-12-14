
"""
    注册器类，可以根据模型名称找到对应的组件
"""
class Registry:
    def __init__(self, name):
        self.name = name
        self._modules = {}

    def register(self, name):
        def decorator(cls):
            if name in self._modules:
                raise KeyError(f"{name} 已经注册")

            self._modules[name] = cls
            return cls
        
        return decorator

    def get(self, name):
        if name not in self._modules:
            raise KeyError(f"{name} 未注册")

        return self._modules[name]

"""
    创建好不同的注册器对象，全局唯一
    模型内部模块
    模型本身模块
    数据读取
    数据加载模块
    损失
    预处理模块
    训练回调
    优化器
    学习率调度器
"""
MODULES = Registry("modules")
MODELS = Registry("models")
DATASETS = Registry("datasets")
DATA_MODULES = Registry("data_modules")
LOSSES = Registry("losses")
TRANSFORMS = Registry("transforms")
CALLBACKS = Registry("callbacks")
OPTIMIZERS = Registry("optimizers")
SCHEDULERS = Registry("schedulers")

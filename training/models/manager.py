from core import BaseManager, Config, MODELS, builder
from .weights import load_weights


class ModelManager(BaseManager):
    """
        按名称管理模型，训练和评测共用同一份模型实例
    """

    config_key = "models"

    def __init__(self, models = None):
        super().__init__(models)

    @classmethod
    def build(cls, config):
        """
            未指定模型类型时，默认使用 SequentialModel
        """
        defaults = {"type": "sequential_model"}

        configs = Config.merge_configs(defaults, config, recursive = False)
        models = builder.build_components(configs, MODELS)
        manager = cls(models)
        manager.config = configs
        return manager

    @property
    def models(self):
        return self.items

    def get(self, name = None):
        """
            单模型可以省略名称，多模型按配置中的名称获取
        """
        if name is not None:
            return super().get(name)

        if len(self.models) != 1:
            raise ValueError(f"当前有 {len(self.models)} 个模型，请指定模型名称")

        model, = self.models.values()
        return model

    def load_pretrained(self, configs):
        """
            按模型名称加载预训练权重，target 可指定模型中的某个子模块
        """
        for name, config in configs.items():
            model = self.get(name)
            params = config.copy()
            target = params.pop("target", None)
            if target is not None:
                model = model.get_submodule(target)
            load_weights(model, **params)

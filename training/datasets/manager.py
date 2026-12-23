from core import BaseManager, Config
from utils import get_num_workers
from .dataloader import create_dataloaders
from .datasets import get_classes


class DataManager(BaseManager):
    """
        按名称注册、获取和移除 DataLoader
    """

    config_key = "data"

    def __init__(self, items = None):
        super().__init__(items)
        self.config = None

    @classmethod
    def build(cls, config, stage = None, manager = None, *, cpu_threads = "auto"):
        """
            先确定数据加载进程数，指定阶段时再构建对应的加载器
        """
        defaults = {
            "batch_size": 64,
            "num_workers": "auto",
            "splitter": None,
            "collate_fn": None
        }
        if manager is None:
            manager = cls()

        if manager.config is None or config is not manager.config:
            settings = Config.merge_config(defaults, config or {})
            settings["num_workers"] = get_num_workers(settings["num_workers"], cpu_threads)
            manager.config = settings

        if stage is not None:
            manager.load(stage)
        return manager

    @property
    def loaders(self):
        return self.items

    def get_context(self, name, split):
        """
            类别名称从对应的数据集读取，其他字段从数据配置中获取
        """
        if name == "classes":
            return get_classes(self.get(split).dataset)
        return self.config.get(name)

    def load(self, stage):
        """
            按阶段注册加载器，复用已构建的训练集和测试集加载器
        """
        if stage in self.loaders:
            return

        loaders = create_dataloaders(self.config, stage)
        for name, loader in loaders.items():
            self.register(name, loader)

from .cache import FixedSampleCache
from .selector import SampleSelector
from .utils import select_samples


"""
—————————————————————————————————————————— 样本调度 ——————————————————————————————————————————
"""

class SamplePlan:
    """
        按数据集分别选取样本，同一数据集的固定样本共用缓存和推理批次
    """

    def __init__(self, configs, loader = None, val_loader = None, visualization_batch = None):
        self.visualization_batch = visualization_batch
        self.configs = {}
        self.immediate = set()
        self.caches = {}
        self.active = set()
        current = {}
        validation = {}

        for name, config in configs.items():
            event = config["event"]
            stage = config["stage"]
            fixed = config.get("fixed", False)
            if stage == "eval":
                split = config.get("split", "test")
                events = ("on_batch_end", "on_test_end")
                if split != "test":
                    raise ValueError(f"{name} 独立评测只能使用测试集")
            else:
                split = config.get("split", "train")
                events = ("on_batch_end", "on_epoch_end", "on_train_end")
                if split not in ("train", "val"):
                    raise ValueError(f"{name} 训练阶段的 split 必须为 train 或 val")

            if event not in events:
                raise ValueError(f"{name} 在当前阶段不支持 {event}")
            if config.get("mode") == "all" and event != "on_batch_end":
                raise ValueError("绘制全部图片请使用 on_batch_end，避免缓存整个数据集")
            if stage == "train" and config.get("interval", 1) <= 0:
                continue

            if split == "val":
                if val_loader is None:
                    raise ValueError(f"{name} 需要验证集，请配置 val_datasets 或 splitter")
                if not fixed:
                    raise ValueError(f"{name} 选取验证集样本时需要 fixed: true")
                validation[name] = config
            else:
                current[name] = config

            if fixed and (stage != "train" or event not in ("on_epoch_end", "on_train_end")):
                raise ValueError("固定样本仅支持训练阶段的 on_epoch_end 或 on_train_end")
            if event == "on_batch_end" and config["scope"] in ("temporary", "batch"):
                self.immediate.add(name)
            self.configs[name] = config

        self.selector = self._build_selector(current, loader)
        self._cache_samples("train", loader, self.selector.fixed_indices)
        if validation:
            val_selector = self._build_selector(validation, val_loader)
            self._cache_samples("val", val_loader, val_selector.fixed_indices)

    def reset(self, epoch, epochs):
        """
            按轮次筛选本轮需要处理的配置
        """
        self.active.clear()
        for name, config in self.configs.items():
            if config["event"] == "on_train_end":
                if epoch != epochs:
                    continue
            elif epoch % config.get("interval", 1) != 0:
                continue
            self.active.add(name)

        self.selector.reset(self.active)

    def select(self, batch, index):
        if not self.selector.active_names:
            return {}
        if self.visualization_batch is not None:
            batch = self.visualization_batch(batch)
        return select_samples(batch, index, self.selector, self.immediate)

    def fixed_batches(self):
        for cache in self.caches.values():
            yield from cache.batches(self.active, self.visualization_batch)

    def _build_selector(self, configs, loader):
        """
            使用当前数据集的样本数、批次数和批次大小构建选择器
        """
        if not configs:
            return SampleSelector({}, 0, 0)

        return SampleSelector(configs, len(loader.dataset), len(loader), loader.batch_size)

    def _cache_samples(self, split, loader, indices):
        """
            按已选索引缓存固定样本，训练集和验证集各自保存一份
        """
        if not indices:
            return

        cache = FixedSampleCache()
        cache.load_indices(loader, indices)
        self.caches[split] = cache

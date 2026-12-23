from .cache import FixedSampleCache
from .selector import SampleSelector, dataset_indices, select_samples


"""
—————————————————————————————————————————— 样本调度 ——————————————————————————————————————————
"""

class SamplePlan:
    """
        当前批次按位置选样，单独推理按数据集索引读取，固定样本只加载一次
    """

    def __init__(self, configs, loaders, extra, visualization_batch, immediate):
        self.visualization_batch = visualization_batch
        self.immediate = immediate
        self.active = set(configs)
        self.selectors = {}
        self.caches = {}
        self.fresh = {}

        current = {}
        fixed = {}
        for name, config in configs.items():
            source = config["data_source"]
            loader = loaders[source]
            if loader is None:
                raise ValueError(f"{name} 需要 {source} 数据集")
            if name not in extra:
                current.setdefault(source, {})[name] = config
                continue

            indices = dataset_indices(config, len(loader.dataset), loader.batch_size)
            if config["fixed"]:
                fixed.setdefault(source, {})[name] = indices
            else:
                self.fresh.setdefault(source, {})[name] = indices

        self.loaders = loaders
        for source, items in current.items():
            loader = loaders[source]
            self.selectors[source] = SampleSelector(items, len(loader.dataset), len(loader))

        for source, indices in fixed.items():
            cache = FixedSampleCache()
            cache.load_indices(loaders[source], indices)
            self.caches[source] = cache

    def reset(self, active):
        """
            每轮重置批次位置，固定样本沿用原缓存
        """
        self.active = active
        for selector in self.selectors.values():
            selector.reset(active)

    def select(self, batch, index, source):
        selector = self.selectors.get(source)
        if selector is None or not selector.active_names:
            return {}

        view = self.visualization_batch(batch)
        return select_samples(view, index, selector, self.immediate)

    def extra_batches(self, names):
        """
            只读取本次触发的样本，非固定样本每次重新执行数据集预处理
        """
        active = self.active & names
        for cache in self.caches.values():
            yield from cache.batches(active, self.visualization_batch)

        for source, groups in self.fresh.items():
            indices = {}
            for name, group in groups.items():
                if name in active:
                    indices[name] = group
            if indices:
                cache = FixedSampleCache()
                cache.load_indices(self.loaders[source], indices)
                yield from cache.batches(active, self.visualization_batch)

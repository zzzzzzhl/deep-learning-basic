from core import SAMPLE_TRANSFORMS, builder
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
        self.transforms = _build_transforms(configs)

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

    def input_batches(self, task, batch, samples):
        """
            相同变换的采集项共用一次前向，原图和标注保留在 samples 中
            变换依次返回 (组合参数, 模型批次)，保持样本在批次中的位置不变
            组合参数用字典表示时，绘图可指定其中一个字段逐行对比
        """
        for transform, names in self.transforms:
            selected = {}
            for name in names:
                if name in samples:
                    selected[name] = samples[name]
            if not selected:
                continue

            if transform is None:
                yield None, task.prepare_hook_batch(batch), selected
                continue

            for variant, inputs in transform(task, batch):
                yield variant, inputs, selected


"""
—————————————————————————————————————————— 样本变换 ——————————————————————————————————————————
"""

def _build_transforms(configs):
    """按函数名和参数分组，每组只构建一次变换。"""
    groups = []
    for name, config in configs.items():
        transform = config.get("transform")
        for settings, names in groups:
            if settings == transform:
                names.append(name)
                break
        else:
            groups.append((transform, [name]))

    transforms = []
    for settings, names in groups:
        func = None
        if settings:
            func = builder.build(settings["func"], SAMPLE_TRANSFORMS, **settings.get("params", {}))
        transforms.append((func, names))
    return transforms

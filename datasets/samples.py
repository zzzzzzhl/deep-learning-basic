import random

import numpy as np
import torch
from torch.utils.data import default_collate

from utils.device import move_to_device
from .selection import SampleSelector, select_fixed_indices


"""
—————————————————————————————————————————— 批次取样 ————————————————————————————————————————
"""

def get_batch_sample(batch, position):
    """
        按批内位置获取输入和标签
    """
    inputs, targets = batch
    return inputs[position], targets[position]


def select_samples(batch, batch_index, selector, immediate = ()):
    """
        选择器计算索引，直接从当前批次取样，避免重复读取数据集
    """
    start = selector.start
    count = len(batch[0])
    positions = selector.select(batch_index, count)
    return get_samples(batch, positions, get_batch_sample, start, immediate)


def _prepare_sample(sample, copy):
    """
        按批绘图直接复用 CPU 输入，跨批保存时拷贝选中的样本
    """
    value, target = sample
    if torch.is_tensor(value):
        value = value.detach().to("cpu", copy = copy)
    else:
        value = move_to_device(value, "cpu")
    target = move_to_device(target, "cpu")
    return value, target


def get_samples(batch, positions, get_batch_sample, start = 0, immediate = ()):
    """
        immediate 中的配置在当前批次绘图，相同使用方式的配置共用样本
    """
    samples = {}
    selected = {}
    for name, indices in positions.items():
        selected[name] = {}
        copy = name not in immediate
        for position in indices:
            key = (position, copy)
            if key not in samples:
                sample = get_batch_sample(batch, position)
                value, target = _prepare_sample(sample, copy)
                samples[key] = (start + position, value, target)
            selected[name][position] = samples[key]
    return selected


"""
—————————————————————————————————————————— 固定样本缓存 ————————————————————————————————————————
"""

class FixedSampleCache:
    """
        按数据集索引缓存样本，同一张图只保存一份
    """

    def __init__(self):
        self.samples = {}
        self.indices = {}
        self.batch_size = None

    def load(self, loader, configs, get_batch_sample = get_batch_sample):
        """
            在训练开始时按数据集索引缓存固定样本，不改变训练集的打乱顺序
        """
        indices = select_fixed_indices(configs, len(loader.dataset), loader.batch_size)
        self.load_indices(loader, indices, get_batch_sample)

    def load_indices(self, loader, indices, get_batch_sample = get_batch_sample):
        """
            直接使用选择器算好的索引，只读取并缓存实际数据
        """
        self.samples = {}
        self.indices = indices
        self.batch_size = loader.batch_size
        if not indices:
            return

        # 预处理可能包含随机增强，恢复随机状态以免影响后续训练
        python_state = random.getstate()
        numpy_state = np.random.get_state()
        try:
            with torch.random.fork_rng(devices = []):
                self._load_samples(loader, get_batch_sample)
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)

    def _load_samples(self, loader, get_batch_sample):
        indices = set()
        for group in self.indices.values():
            indices.update(group)
        indices = sorted(indices)

        for start in range(0, len(indices), self.batch_size):
            group = indices[start:start + self.batch_size]
            items = []
            for index in group:
                items.append(loader.dataset[index])
            batch = loader.collate_fn(items)
            for position, index in enumerate(group):
                sample = get_batch_sample(batch, position)
                value, target = _prepare_sample(sample, copy = True)
                self.samples[index] = (index, value, target)

    def batches(self, configs, collate_inputs = default_collate):
        """
            合并本轮需要的固定样本，同一份输入只参与一次推理
        """
        if not self.indices:
            return

        requests = {}
        for name, indices in self.indices.items():
            if name in configs:
                for index in indices:
                    requests.setdefault(index, []).append(name)

        indices = list(requests)
        for start in range(0, len(indices), self.batch_size):
            inputs = []
            selected = {}
            group = indices[start:start + self.batch_size]
            for position, index in enumerate(group):
                sample = self.samples[index]
                inputs.append(sample[1])
                for name in requests[index]:
                    selected.setdefault(name, {})[position] = sample
            yield collate_inputs(inputs), selected


"""
—————————————————————————————————————————— 样本调度 ————————————————————————————————————————
"""

class SamplePlan:
    """
        按数据集分别选取样本，同一数据集的固定样本共用缓存和推理批次
    """

    def __init__(self, configs, loader = None, val_loader = None):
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
            if event == "on_batch_end":
                self.immediate.add(name)
            self.configs[name] = config

        if current:
            self.selector = SampleSelector(current, len(loader.dataset), len(loader), loader.batch_size)
        else:
            self.selector = SampleSelector({}, 0, 0)

        if self.selector.fixed_indices:
            self.caches["train"] = FixedSampleCache()
            self.caches["train"].load_indices(loader, self.selector.fixed_indices)
        if validation:
            self.caches["val"] = FixedSampleCache()
            self.caches["val"].load(val_loader, validation)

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
        return select_samples(batch, index, self.selector, self.immediate)

    def fixed_batches(self):
        for cache in self.caches.values():
            yield from cache.batches(self.active)

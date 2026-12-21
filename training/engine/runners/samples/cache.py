import random

import numpy as np
import torch

from .utils import get_batch_sample, prepare_sample


"""
—————————————————————————————————————————— 固定样本缓存 ——————————————————————————————————————————
"""

class FixedSampleCache:
    """
        按数据集索引缓存样本，同一张图只保存一份
    """

    def __init__(self):
        self.samples = {}
        self.indices = {}
        self.batch_size = None
        self.collate_fn = None

    def load_indices(self, loader, indices):
        """
            直接使用选择器算好的索引，只读取并缓存实际数据
        """
        self.samples = {}
        self.indices = indices
        self.batch_size = loader.batch_size
        self.collate_fn = loader.collate_fn
        if not indices:
            return

        # 预处理可能包含随机增强，恢复随机状态以免影响后续训练
        python_state = random.getstate()
        numpy_state = np.random.get_state()
        try:
            with torch.random.fork_rng(devices = []):
                self._load_samples(loader)
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)

    def batches(self, configs, visualization_batch = None):
        """
            按原加载器的方式组装输入和标签，多个钩子共用同一批样本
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
            group = indices[start:start + self.batch_size]
            items = []
            for index in group:
                items.append(self.samples[index])
            batch = self.collate_fn(items)

            # 只提取绘图需要的数据，完整批次交给任务执行前向传播
            view = visualization_batch(batch) if visualization_batch is not None else batch
            selected = {}
            for position, index in enumerate(group):
                value, target = get_batch_sample(view, position)
                sample = (index, value, target)
                for name in requests[index]:
                    selected.setdefault(name, {})[position] = sample
            yield batch, selected

    def _load_samples(self, loader):
        indices = set()
        for group in self.indices.values():
            indices.update(group)
        for index in sorted(indices):
            self.samples[index] = prepare_sample(loader.dataset[index], copy = True)

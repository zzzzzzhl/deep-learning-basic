import random

import numpy as np
import torch
from torch.utils.data import default_collate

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

    def load_indices(self, loader, indices):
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
                self._load_samples(loader)
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)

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

    def _load_samples(self, loader):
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
                value, target = prepare_sample(sample, copy = True)
                self.samples[index] = (index, value, target)

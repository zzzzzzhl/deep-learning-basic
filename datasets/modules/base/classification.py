from copy import copy

import torch
from torch.utils.data import random_split

from core import get_defaults
from .data_module import BaseDataModule
from ...transforms import ClassificationTransform


_defaults = get_defaults("classification_data")


class ClassificationDataModule(BaseDataModule):
    """分类数据模块，子类通过 dataset_class 指定数据集。"""

    dataset_class = None

    def __init__(self, data_dir, batch_size, num_workers,
                 train_transform=None, val_transform=None, test_transform=None,
                 val_size=_defaults["val_size"], seed=_defaults["seed"], collate_fn=None):
        super().__init__(
            data_dir, batch_size, num_workers,
            train_transform=self._build_transform(train_transform),
            val_transform=self._build_transform(val_transform),
            test_transform=self._build_transform(test_transform),
            collate_fn=collate_fn,
        )
        self.val_size = val_size
        self.seed = seed

    @staticmethod
    def _build_transform(config):
        if config is None or callable(config):
            return config
        if not isinstance(config, list):
            raise TypeError("分类预处理配置应为变换列表")
        return ClassificationTransform(config)

    def setup(self):
        if self.dataset_class is None:
            raise NotImplementedError("请在子类中指定 dataset_class")

        dataset = self.dataset_class(self.data_dir, train=True)
        size = len(dataset)

        # val_size 可指定样本数，也可指定比例，例如 0.1。
        val_size = self.val_size
        if isinstance(val_size, float) and 0 < val_size < 1:
            val_size = round(size * val_size)
        if type(val_size) is not int or not 0 < val_size < size:
            raise ValueError("val_size 必须使训练集和验证集都至少包含一个样本")

        self.train_dataset, self.val_dataset = random_split(
            dataset,
            [size - val_size, val_size],
            generator=torch.Generator().manual_seed(self.seed),
        )

        # 浅拷贝只分开预处理配置，底层图片和标签仍然共享。
        self.val_dataset.dataset = copy(dataset)
        self.train_dataset.dataset.transform = self.train_transform
        self.val_dataset.dataset.transform = self.val_transform

        self.test_dataset = self.dataset_class(
            self.data_dir, train=False, transform=self.test_transform
        )

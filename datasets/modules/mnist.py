import torch
from copy import copy
from torch.utils.data import random_split

from datasets.data_module import BaseDataModule
from core.register import DATA_MODULES
from datasets.sources.mnist import MNISTDataset

"""
    MNIST数据集加载，加载训练集和测试验证集
"""
@DATA_MODULES.register("mnist")
class MNISTDataModule(BaseDataModule):
    def setup(self):
        dataset = MNISTDataset(self.data_dir, train=True)

        # 划分训练集和验证集
        self.train_dataset, self.val_dataset = random_split(
            dataset,
            [55000, 5000],
            generator=torch.Generator().manual_seed(42)
        )

        # 共享原始数据，独立设置预处理
        self.val_dataset.dataset = copy(dataset)
        self.train_dataset.dataset.transform = self.train_transform
        self.val_dataset.dataset.transform = self.val_transform

        # 测试集
        self.test_dataset = MNISTDataset(
            self.data_dir,
            train=False,
            transform=self.test_transform
        )
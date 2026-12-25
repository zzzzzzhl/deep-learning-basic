import torch
from torchvision.datasets import CIFAR10, CIFAR100

from core import DATASETS
from .base import BaseDataset


class CIFARDataset(BaseDataset):
    """
        读取本地 CIFAR 数据集，返回 RGB 图片和类别编号
        dataset_class：由子类指定对应的 torchvision 数据集
    """

    dataset_class: type

    def __init__(self, data_dir, train = True, transform = None):
        super().__init__(data_dir, transform)

        dataset = self.dataset_class(root = data_dir, train = train, download = False)
        self.classes = dataset.classes

        # 将 [N, H, W, C] 转为 [N, C, H, W]，读取单张图片时再转为浮点数
        self.images = torch.from_numpy(dataset.data).permute(0, 3, 1, 2)
        self.labels = torch.tensor(dataset.targets, dtype = torch.long)

    def __len__(self):
        return len(self.images)

    def load_sample(self, index):
        image = self.images[index].float() / 255.0
        label = self.labels[index]
        return image, label


@DATASETS.register("cifar10", num_classes = 10, in_channels = 3)
class CIFAR10Dataset(CIFARDataset):
    dataset_class = CIFAR10


@DATASETS.register("cifar100", num_classes = 100, in_channels = 3)
class CIFAR100Dataset(CIFARDataset):
    dataset_class = CIFAR100

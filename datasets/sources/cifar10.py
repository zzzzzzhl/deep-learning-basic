import torch

from core import DATASETS
from ..base import BaseDataset


@DATASETS.register("cifar10")
class CIFAR10Dataset(BaseDataset):
    """读取本地 CIFAR-10，返回 RGB 图像和类别标签。"""

    def __init__(self, data_dir, train=True, transform=None):
        super().__init__(data_dir, transform)

        # 仅在使用 CIFAR-10 时加载 torchvision。
        from torchvision.datasets import CIFAR10

        dataset = CIFAR10(root=data_dir, train=train, download=False)

        # 将 [N, H, W, C] 转为 [N, C, H, W]，保留 uint8 以节省内存。
        self.images = torch.from_numpy(dataset.data).permute(0, 3, 1, 2)
        self.labels = torch.tensor(dataset.targets, dtype=torch.long)

    def __len__(self):
        return len(self.images)

    def load_sample(self, index):
        image = self.images[index].float() / 255.0
        label = self.labels[index]
        return image, label

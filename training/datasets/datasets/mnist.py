import torch
import numpy as np
from pathlib import Path

from core import DATASETS
from .base import BaseDataset

@DATASETS.register("mnist", num_classes = 10, in_channels = 1)
class MNISTDataset(BaseDataset):
    def __init__(self, data_dir, train = True, transform = None):
        super().__init__(data_dir, transform)

        data_dir = Path(data_dir)
        prefix = "train" if train else "t10k"
        
        # 读取图片
        images = np.fromfile(
            data_dir / f"{prefix}-images.idx3-ubyte",
            dtype=np.uint8,
            offset=16
        ).reshape(-1, 28, 28)

        # 读取标签
        labels = np.fromfile(
            data_dir / f"{prefix}-labels.idx1-ubyte",
            dtype=np.uint8,
            offset=8
        )

        self.images = torch.from_numpy(images).unsqueeze(1)
        self.labels = torch.from_numpy(labels).long()

    def __len__(self):
        return len(self.images)

    def load_sample(self, index):
        image = self.images[index].float() / 255.0
        label = self.labels[index]

        return image, label

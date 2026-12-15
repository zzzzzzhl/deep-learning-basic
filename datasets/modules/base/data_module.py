from abc import ABC, abstractmethod
from torch.utils.data import DataLoader

from core import builder

class BaseDataModule(ABC):
    """
        数据加载的基类，需要传入的参数
        数据集地址
        batchsize大小
        几个进程加载数据
        训练预处理
        验证预处理
        测试预处理
    """

    def __init__(self, data_dir, batch_size, num_workers,
                 train_transform=None, val_transform=None, test_transform=None,
                 collate_fn=None):

        self.data_dir = data_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.collate_fn = builder.build_collate(collate_fn)

        self.train_transform = train_transform
        self.val_transform = val_transform
        self.test_transform = test_transform

        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None

    @abstractmethod
    def setup(self):
        pass

    def _get_loader(self, dataset, shuffle=False):
        if dataset is None:
            return None

        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            collate_fn=self.collate_fn,
        )

    def train_dataloader(self):
        return self._get_loader(self.train_dataset, shuffle=True)

    def val_dataloader(self):
        return self._get_loader(self.val_dataset)

    def test_dataloader(self):
        return self._get_loader(self.test_dataset)

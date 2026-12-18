from torch.utils.data import DataLoader, Subset

from core import BaseManager
from .selection import select_dataset_indices
from .utils import get_classes


class DataManager(BaseManager):
    """
        按需加载并复用训练集、验证集和测试集，提供各阶段的 DataLoader
        sources：各阶段的数据集或延迟创建数据集的函数
    """

    def __init__(self, sources = None, *, batch_size, num_workers, collate_fn = None):
        super().__init__()
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.collate_fn = collate_fn
        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None
        self._class_stage = None
        if sources is not None:
            for name, source in sources.items():
                self.register(name, source)

    @property
    def sources(self):
        return self.items

    @property
    def classes(self):
        """
            读取当前训练或评测数据集的类别，移除其他数据源不影响当前阶段
        """
        if self._class_stage == "train":
            return get_classes(self.train_dataset)
        if self._class_stage == "test":
            return get_classes(self.test_dataset)
        return None

    def register(self, name, source):
        """
            train_val 一次提供训练集和验证集，不能再分别注册这两个阶段
        """
        if name == "train_val" and ("train" in self.sources or "val" in self.sources):
            raise ValueError("训练集或验证集已经单独注册")
        if name in ("train", "val") and "train_val" in self.sources:
            raise ValueError("已经注册 train_val，不能再单独注册训练集或验证集")
        return super().register(name, source)

    def remove(self, name):
        """
            移除数据源时一起释放已加载的数据集
        """
        source = super().remove(name)
        if name in ("train", "train_val"):
            self.train_dataset = None
        if name in ("val", "train_val"):
            self.val_dataset = None
        if name == "test":
            self.test_dataset = None
        return source

    def clear(self):
        super().clear()
        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None
        self._class_stage = None

    def _get_dataset(self, stage):
        """
            首次请求训练集或验证集时只划分一次，评测只加载测试集
        """
        name = stage
        if stage in ("train", "val") and "train_val" in self.sources:
            name = "train_val"
        if name not in self.sources:
            return None

        dataset = self.get(name)
        if callable(dataset):
            dataset = dataset()

        if name == "train_val":
            self.train_dataset, self.val_dataset = dataset
            if stage == "train":
                return self.train_dataset
            return self.val_dataset
        return dataset

    def _get_loader(self, dataset, shuffle = False):
        if dataset is None:
            return None

        return DataLoader(
            dataset,
            batch_size = self.batch_size,
            shuffle = shuffle,
            num_workers = self.num_workers,
            collate_fn = self.collate_fn
        )

    def train_dataloader(self):
        if self.train_dataset is None:
            self.train_dataset = self._get_dataset("train")

        self._class_stage = "train"
        return self._get_loader(self.train_dataset, shuffle = True)

    def val_dataloader(self):
        if self.val_dataset is None:
            self.val_dataset = self._get_dataset("val")

        return self._get_loader(self.val_dataset)

    def test_dataloader(self, mode, index, batch_indices):
        """
            按测试集索引选择单张图片、指定批次或全部样本，保留完整测试集供下次使用
        """
        if self.test_dataset is None:
            self.test_dataset = self._get_dataset("test")

        dataset = self.test_dataset
        if dataset is None or len(dataset) == 0:
            raise ValueError("请配置非空的测试集 test_datasets")

        self._class_stage = "test"

        indices = select_dataset_indices(len(dataset), mode, index, self.batch_size, batch_indices)
        if indices is not None:
            dataset = Subset(dataset, indices)
        return self._get_loader(dataset)

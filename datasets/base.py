from abc import ABC, abstractmethod
from torch.utils.data import Dataset

class BaseDataset(Dataset, ABC):
    """
        加载单个数据的基类
    """

    def __init__(self, data_dir, transform = None):
        self.data_dir = data_dir
        self.transform = transform

    @abstractmethod
    def __len__(self):
        pass

    
    @abstractmethod
    def load_sample(self, index):
        pass

    def __getitem__(self, index):
        sample = self.load_sample(index)

        if self.transform is not None:
            sample = self.transform(sample)

        return sample


class TransformedDataset(BaseDataset):
    """
        为划分后的子集设置独立的预处理，不复制或修改原始数据集
    """

    def __init__(self, dataset, transform = None):
        super().__init__(data_dir = None, transform = transform)
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def load_sample(self, index):
        return self.dataset[index]

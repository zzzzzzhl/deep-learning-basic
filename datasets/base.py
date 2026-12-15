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
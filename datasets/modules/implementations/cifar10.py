from core import DATA_MODULES
from ...sources import CIFAR10Dataset
from ..base import ClassificationDataModule


@DATA_MODULES.register("cifar10")
class CIFAR10DataModule(ClassificationDataModule):
    dataset_class = CIFAR10Dataset

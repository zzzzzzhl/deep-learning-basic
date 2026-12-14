from core import DATA_MODULES
from ...sources import MNISTDataset
from ..base import ClassificationDataModule


@DATA_MODULES.register("mnist")
class MNISTDataModule(ClassificationDataModule):
    dataset_class = MNISTDataset

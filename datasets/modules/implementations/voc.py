from core import DATA_MODULES
from ..base.detection import DetectionDataModule
from ...sources.voc import VOCDataset


@DATA_MODULES.register("voc")
class VOCDataModule(DetectionDataModule):
    dataset_class = VOCDataset
from core import DATASETS
from ..base import BaseDataset
from torchvision.datasets import VOCDetection
import torch

@DATASETS.register("voc")
class VOCDataset(BaseDataset):
    """
        直接复用torchvision中的已有的解析库
        最终返回的数据
        {
            box:x,y,w,h
            label:1
        }
    """

    CLASSES = (
        "aeroplane", "bicycle", "bird", "boat", "bottle",
        "bus", "car", "cat", "chair", "cow",
        "diningtable", "dog", "horse", "motorbike", "person",
        "pottedplant", "sheep", "sofa", "train", "tvmonitor"
    )

    def __init__(self, data_dir, year = "2007", split = "train", transform = None):
        super().__init__(data_dir, transform)


        self.dataset = VOCDetection(root = data_dir, year = year, image_set = split, download = False)

    def __len__(self):
        return len(self.dataset)

    def load_sample(self, index):
        image, annotation = self.dataset[index]

        objects = annotation["annotation"]["object"]
        boxes = []
        labels = []

        for obj in objects:
            name = obj["name"]
            bbox = obj["bndbox"]

            xmin = float(bbox["xmin"]) - 1
            ymin = float(bbox["ymin"]) - 1
            xmax = float(bbox["xmax"])
            ymax = float(bbox["ymax"])

            boxes.append([xmin, ymin, xmax, ymax])
            labels.append(self.CLASSES.index(name))

        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor(labels, dtype=torch.long)
        }
        return image, target

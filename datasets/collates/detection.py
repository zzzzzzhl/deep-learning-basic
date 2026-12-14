import torch

from core import COLLATES


@COLLATES.register("DetectionCollate")
class DetectionCollate:
    """堆叠同尺寸图片，每张图片的标注单独保留。"""

    def __call__(self, batch):
        images, targets = zip(*batch)
        return torch.stack(images), list(targets)

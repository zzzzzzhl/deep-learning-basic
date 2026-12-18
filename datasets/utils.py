import torch
from torch.utils.data import ConcatDataset, Subset, random_split

from core import COLLATES, SPLITTERS
from .base import TransformedDataset


"""
—————————————————————————————————————————— 数据集类别 ————————————————————————————————————————
"""

def get_classes(dataset):
    """
        从数据集读取类别名称，未提供时返回 None
    """
    if isinstance(dataset, (Subset, TransformedDataset)):
        return get_classes(dataset.dataset)

    if isinstance(dataset, ConcatDataset):
        # 拼接时已检查类别顺序，读取其中提供了类别名称的数据集
        for source in dataset.datasets:
            classes = get_classes(source)
            if classes is not None:
                return classes
        return None

    classes = getattr(dataset, "CLASSES", None)
    if classes is None:
        classes = getattr(dataset, "classes", None)
    return classes


"""
—————————————————————————————————————————— 数据集划分 ————————————————————————————————————————
"""

def split_train_val(source, splitter, train_transform, val_transform):
    """
        两个子集共享原始数据，各自持有独立的预处理
    """
    dataset = source()
    train, val = splitter(dataset)
    train = TransformedDataset(train, train_transform)
    val = TransformedDataset(val, val_transform)
    return train, val


@SPLITTERS.register("RandomSplit")
def random_splitter(dataset, val_size, seed):
    """
        按固定随机种子划分训练集和验证集
        val_size：验证集样本数，或 0 到 1 之间的比例
        randomsplit参数：数据集，训练集大小和验证集大小，随机种子
    """
    size = len(dataset)
    if isinstance(val_size, float) and 0 < val_size < 1:
        val_size = round(size * val_size)

    if type(val_size) is not int or not 0 < val_size < size:
        raise ValueError("val_size 必须使训练集和验证集都至少包含一个样本")

    return random_split(
        dataset,
        [size - val_size, val_size],
        generator = torch.Generator().manual_seed(seed)
    )


"""
—————————————————————————————————————————— 批次组装 ————————————————————————————————————————
"""

@COLLATES.register("DetectionCollate")
class DetectionCollate:
    """堆叠同尺寸图片，每张图片的标注单独保留。"""

    def __call__(self, batch):
        images, targets = zip(*batch)
        return torch.stack(images), list(targets)

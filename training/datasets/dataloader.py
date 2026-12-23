from torch.utils.data import DataLoader, Subset

from .selection import select_dataset_indices
from .datasets import (
    build_collate, build_train_datasets, build_test_dataset, build_transform
)


"""
—————————————————————————————————————————— 批次变换 ——————————————————————————————————————————
"""

class BatchDataLoader(DataLoader):
    """
        collate_fn 负责组装样本，batch_transform 依次处理组装后的完整批次
    """

    def __init__(self, *args, batch_transform = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.batch_transform = batch_transform

    def __iter__(self):
        batches = super().__iter__()
        if self.batch_transform is None:
            return batches
        return map(self.batch_transform, batches)


def build_batch_transform(config, split):
    """
        训练、验证和测试分别读取自己的批次变换，未配置时直接返回原批次
    """
    transforms = config.get(f"{split}_batch_transform")
    return build_transform(transforms, config)


"""
—————————————————————————————————————————— 数据加载器构建 ——————————————————————————————————————————
"""

def create_dataloaders(config, stage):
    """
        按阶段构建加载器，独立评测时只读取测试集
    """
    if stage == "train":
        train, val = build_train_datasets(config)
        datasets = {"train": train}
        if val is not None:
            datasets["val"] = val
    elif stage == "test":
        datasets = {"test": build_test_dataset(config)}
    else:
        raise ValueError(f"不支持的数据加载阶段：{stage}")

    collate_fn = build_collate(config["collate_fn"])
    loaders = {}
    for split, dataset in datasets.items():
        loaders[split] = build_dataloader(
            dataset,
            batch_size = config["batch_size"],
            num_workers = config["num_workers"],
            collate_fn = collate_fn,
            shuffle = split == "train",
            batch_transform = build_batch_transform(config, split)
        )
    return loaders


def build_dataloader(dataset, batch_size, num_workers, collate_fn = None,
                     shuffle = False, batch_transform = None):
    """
        将数据集和批次组装方式交给 DataLoader，训练时打乱样本顺序
    """
    return BatchDataLoader(
        dataset,
        batch_size = batch_size,
        num_workers = num_workers,
        collate_fn = collate_fn,
        batch_transform = batch_transform,
        shuffle = shuffle
    )


def select_test_loader(loader, mode, index, batch_indices):
    """
        全量评测复用原加载器，指定样本或批次时为选中的子集创建加载器
    """
    dataset = loader.dataset
    indices = select_dataset_indices(len(dataset), mode, index, loader.batch_size, batch_indices)
    if indices is None:
        return loader

    return build_dataloader(
        Subset(dataset, indices),
        batch_size = loader.batch_size,
        num_workers = loader.num_workers,
        collate_fn = loader.collate_fn,
        batch_transform = getattr(loader, "batch_transform", None)
    )

from torch.utils.data import DataLoader, Subset

from .selection import select_dataset_indices
from .datasets import build_collate, build_train_datasets, build_test_dataset


def create_dataloaders(config, stage):
    """
        按阶段构建加载器，独立评测时只读取测试集
    """
    params = {
        "batch_size": config["batch_size"],
        "num_workers": config["num_workers"],
        "collate_fn": build_collate(config["collate_fn"])
    }

    if stage == "train":
        train, val = build_train_datasets(config)
        loaders = {"train": build_dataloader(train, shuffle = True, **params)}
        if val is not None:
            loaders["val"] = build_dataloader(val, **params)
        return loaders

    if stage == "test":
        test = build_test_dataset(config)
        return {"test": build_dataloader(test, **params)}

    raise ValueError(f"不支持的数据加载阶段：{stage}")


def build_dataloader(dataset, batch_size, num_workers, collate_fn = None, shuffle = False):
    """
        将数据集和批次组装方式交给 DataLoader，训练时打乱样本顺序
    """
    return DataLoader(
        dataset,
        batch_size = batch_size,
        num_workers = num_workers,
        collate_fn = collate_fn,
        shuffle = shuffle
    )


def select_test_loader(loader, mode, index, batch_indices):
    """
        全量评测复用原加载器，指定图片或批次时为选中的子集创建加载器
    """
    dataset = loader.dataset
    indices = select_dataset_indices(len(dataset), mode, index, loader.batch_size, batch_indices)
    if indices is None:
        return loader

    return build_dataloader(
        Subset(dataset, indices),
        batch_size = loader.batch_size,
        num_workers = loader.num_workers,
        collate_fn = loader.collate_fn
    )

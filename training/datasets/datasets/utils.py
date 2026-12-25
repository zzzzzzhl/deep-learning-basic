from pathlib import Path

import torch
from torch.utils.data import ConcatDataset, Subset, random_split

from core import COLLATES, DATASETS, SPLITTERS, TRANSFORMS, builder
from .base import TransformedDataset
from .transforms import build_transform


"""
—————————————————————————————————————————— 数据集构建 ——————————————————————————————————————————
"""

def classification_data(name, batch_size, image_size):
    """分类预设按模型需要缩放图片，使用训练集统计值归一化各个划分。"""
    data_dir = Path(__file__).resolve().parents[1] / "data" / name
    dataset = {"type": name, "data_dir": str(data_dir)}
    transforms = []
    if image_size is not None:
        transforms.append({"type": "Resize", "size": [image_size, image_size]})
    transforms.append({"type": "Normalize"})

    return {
        "batch_size": batch_size,
        "train_datasets": [{**dataset, "train": True}],
        "test_datasets": [{**dataset, "train": False}],
        "splitter": {"type": "RandomSplit", "val_size": 5000},
        "train_transform": transforms,
        "val_transform": transforms
    }


def build_dataset(config, **kwargs):
    """根据注册名称和配置构建单个数据集。"""
    return builder.build(config, DATASETS, **kwargs)


def build_datasets(configs, transform = None):
    """
        单个配置直接创建数据集，多个配置按顺序拼接，未配置时返回 None
    """
    if not configs:
        return None

    if isinstance(configs, (dict, str)):
        configs = [configs]

    params = {} if transform is None else {"transform": transform}
    datasets = []
    for config in configs:
        datasets.append(build_dataset(config, **params))

    return concat_datasets(datasets)


def build_train_datasets(config):
    """
        构建训练集和验证集，支持单独提供验证集或从训练集中划分
    """
    train = build_datasets(config.get("train_datasets"))
    val = build_datasets(config.get("val_datasets"))

    if train is None:
        raise ValueError("训练需要配置 train_datasets")

    # 先划分数据集，避免验证集参与归一化参数统计
    splitter = builder.build(config.get("splitter"), SPLITTERS)
    if splitter is not None:
        if val is not None:
            raise ValueError("不能同时配置 splitter 和 val_datasets")

        train, val = splitter(train)

    _prepare_transform_data(config, train)

    # 训练集和验证集分别配置预处理，读取样本时执行
    train_transform = build_transform(config.get("train_transform"), config)
    val_transform = build_transform(config.get("val_transform"), config)

    train = TransformedDataset(train, train_transform)

    if val is not None:
        val = TransformedDataset(val, val_transform)

    return train, val


def build_test_dataset(config):
    """
        未单独配置测试预处理时复用验证集的预处理
    """
    transform = config.get("test_transform")
    if transform is None:
        transform = config.get("val_transform")

    # 独立评测只使用配置或权重中的参数，不从测试集统计
    test_transform = build_transform(transform, config)
    test = build_datasets(config.get("test_datasets"), test_transform)
    if test is None or len(test) == 0:
        raise ValueError("请配置非空的测试集 test_datasets")
    return test


"""
—————————————————————————————————————————— 数据集类别与拼接 ——————————————————————————————————————————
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


def concat_datasets(datasets):
    """
        拼接多个数据集，确保各数据集的类别编号一致
    """
    if len(datasets) == 1:
        return datasets[0]

    classes = None
    for dataset in datasets:
        names = get_classes(dataset)
        if names is not None:
            names = tuple(names)
            if classes is not None and names != classes:
                raise ValueError("拼接数据集的类别或顺序不一致，请先统一类别编号")
            classes = names

    return ConcatDataset(datasets)


"""
—————————————————————————————————————————— 训练集与验证集划分 ——————————————————————————————————————————
"""

@SPLITTERS.register("RandomSplit")
def random_splitter(dataset, val_size, seed = 42):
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
—————————————————————————————————————————— 数据集归一化 ——————————————————————————————————————————
"""

def compute_mean_std(dataset):
    """
        按通道统计训练集的像素均值和标准差
        dataset：每个样本包含图片和标签，图片为 [C, H, W] 的浮点张量，取值范围为 [0, 1]
        返回两个列表，分别保存各通道的均值和标准差
    """
    total = 0
    square_total = 0
    count = 0

    for index in range(len(dataset)):
        image, _ = dataset[index]
        image = image.double()

        # 对高度和宽度求和，保留通道维度
        total += image.sum(dim = (1, 2))
        square_total += (image ** 2).sum(dim = (1, 2))

        # 每个通道的像素数量
        count += image.shape[1] * image.shape[2]

    # 方差等于平方的均值减去均值的平方，避免浮点误差导致方差为负
    mean = total / count
    std = torch.sqrt((square_total / count - mean ** 2).clamp(min = 0))

    return mean.tolist(), std.tolist()


"""
—————————————————————————————————————————— 变换配置 ——————————————————————————————————————————
"""

def get_transform_config(config, name):
    """
        查看指定阶段补齐后的变换参数，不创建变换实例
    """
    return _resolve_transforms(config.get(name), config)


def _resolve_transforms(configs, data):
    """
        变换可通过 build_params(params, data) 从当前数据配置补齐参数
    """
    if configs is None or callable(configs):
        return configs

    steps = []
    for config in configs:
        item, _, params = builder.resolve_component(config, TRANSFORMS, data)
        step = {"type": item["type"], **params}
        if "transforms" in step:
            step["transforms"] = _resolve_transforms(step["transforms"], data)
        steps.append(step)

    return steps


def _prepare_transform_data(config, dataset):
    """
        划分训练集后，每种变换只准备一次共享数据，优先使用训练阶段的配置
    """
    names = (
        "train_transform", "train_batch_transform",
        "val_transform", "val_batch_transform",
        "test_transform", "test_batch_transform"
    )
    prepared = set()
    for field in names:
        for step in _iter_transforms(config.get(field)):
            name = step["type"]
            if name not in TRANSFORMS:
                continue

            component = TRANSFORMS.get(name)
            prepare = getattr(component, "prepare_data", None)
            if prepare is not None and component not in prepared:
                params = step.copy()
                params.pop("type")
                prepare(params, config, dataset)
                prepared.add(component)


def _iter_transforms(transforms):
    """
        遍历预处理配置，包括组合变换中的子变换
    """
    if transforms is None or callable(transforms):
        return

    for transform in transforms:
        if isinstance(transform, str):
            transform = {"type": transform}
        yield transform
        if "transforms" in transform:
            yield from _iter_transforms(transform["transforms"])


"""
—————————————————————————————————————————— 批次组装 ——————————————————————————————————————————
"""

def build_collate(config):
    """根据配置创建批次组装函数。"""
    return builder.build(config, COLLATES)


@COLLATES.register("DetectionCollate")
class DetectionCollate:
    """堆叠同尺寸图片，每张图片的标注单独保留。"""

    def __call__(self, batch):
        images, targets = zip(*batch)
        return torch.stack(images), list(targets)

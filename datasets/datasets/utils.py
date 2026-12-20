import torch
from torch.utils.data import ConcatDataset, Subset, random_split

from core import COLLATES, DATASETS, SPLITTERS, builder
from .base import TransformedDataset
from .transforms import build_transform


"""
—————————————————————————————————————————— 数据集构建 ——————————————————————————————————————————
"""

def build_dataset(config, **kwargs):
    """根据注册名称和配置构建单个数据集。"""
    return builder.build_from_config(config, DATASETS, **kwargs)


def build_datasets(configs, transform = None):
    """
        单个配置直接创建数据集，多个配置按顺序拼接，未配置时返回 None
    """
    if not configs:
        return None

    if isinstance(configs, (dict, str)):
        configs = [configs]

    datasets = []
    for config in configs:
        if transform is None:
            dataset = build_dataset(config)
        else:
            dataset = build_dataset(config, transform = transform)

        datasets.append(dataset)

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
    splitter = build_splitter(config["splitter"])

    if splitter is not None:
        if val is not None:
            raise ValueError("不能同时配置 splitter 和 val_datasets")

        train, val = splitter(train)

    # 记录本次训练使用的归一化参数，保存权重时一起写入
    normalize = _get_normalize(config, train)
    if normalize is not None:
        config["normalize"] = normalize

    # 训练集和验证集分别配置预处理，读取样本时执行
    train_transform = build_transform(config.get("train_transform"), normalize)
    val_transform = build_transform(config.get("val_transform"), normalize)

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
    test_transform = build_transform(transform, config.get("normalize"))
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

def build_splitter(config):
    """
        创建数据划分函数，输入数据集，返回训练集和验证集
    """
    return builder.build_callable(config, SPLITTERS)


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


def _get_normalize(config, dataset):
    """
        确定本次训练使用的归一化参数，供各数据集和权重保存回调复用
        手动配置优先，缺少的参数从断点恢复或在原始训练集上统计
    """
    for name in ("train_transform", "val_transform", "test_transform"):
        transforms = config.get(name) or []
        if callable(transforms):
            continue

        for transform in transforms:
            if transform == "Normalize":
                transform = {"type": transform}
            if not isinstance(transform, dict) or transform.get("type") != "Normalize":
                continue

            params = (config.get("normalize") or {}).copy()
            params.update(transform)
            if "mean" not in params or "std" not in params:
                mean, std = compute_mean_std(dataset)
                params.setdefault("mean", mean)
                params.setdefault("std", std)

            return {"mean": params["mean"], "std": params["std"]}

    return None


"""
—————————————————————————————————————————— 批次组装 ——————————————————————————————————————————
"""

def build_collate(config):
    """根据配置创建批次组装函数。"""
    return builder.build_callable(config, COLLATES)


@COLLATES.register("DetectionCollate")
class DetectionCollate:
    """堆叠同尺寸图片，每张图片的标注单独保留。"""

    def __call__(self, batch):
        images, targets = zip(*batch)
        return torch.stack(images), list(targets)

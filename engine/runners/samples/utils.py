import torch

from utils.device import move_to_device


"""
—————————————————————————————————————————— 批次取样 ——————————————————————————————————————————
"""

def select_samples(batch, batch_index, selector, immediate = ()):
    """
        选择器计算索引，直接从当前批次取样，避免重复读取数据集
    """
    start = selector.start
    count = len(batch[0])
    positions = selector.select(batch_index, count)
    return get_samples(batch, positions, start, immediate)


def get_samples(batch, positions, start = 0, immediate = ()):
    """
        immediate 中的配置在当前批次绘图，相同使用方式的配置共用样本
    """
    samples = {}
    selected = {}
    for name, indices in positions.items():
        selected[name] = {}
        copy = name not in immediate
        for position in indices:
            key = (position, copy)
            if key not in samples:
                sample = get_batch_sample(batch, position)
                value, target = prepare_sample(sample, copy)
                samples[key] = (start + position, value, target)
            selected[name][position] = samples[key]
    return selected


def get_batch_sample(batch, position):
    """
        按批内位置获取输入和标签
    """
    inputs, targets = batch
    return inputs[position], targets[position]


def prepare_sample(sample, copy):
    """
        按批绘图直接复用 CPU 输入，跨批保存时拷贝选中的样本
    """
    value, target = sample
    if torch.is_tensor(value):
        value = value.detach().to("cpu", copy = copy)
    else:
        value = move_to_device(value, "cpu")
    target = move_to_device(target, "cpu")
    return value, target
